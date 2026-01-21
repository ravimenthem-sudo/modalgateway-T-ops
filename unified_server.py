"""
Unified Modal Gateway Server
Combines SLM, LLM (OpenAI), and RAG backends into a single FastAPI application.
All routes available at the root level - no mounting needed.
Runs on port 8035.
"""

import uvicorn
import os
import sys
import json
import re
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables FIRST
load_dotenv()

# Set working directory to the script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import requests
from typing import Optional, Dict, Any, List
import json
import re
import requests
import logging
import io

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import io
import PyPDF2
try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

# =============================================================================
# CONFIGURATION
# =============================================================================
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or SUPABASE_KEY
PORT = int(os.getenv("PORT", 8035))

# Initialize external clients
from together import Together
from openai import OpenAI

together_client = Together(api_key=TOGETHER_API_KEY)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# =============================================================================
# MAIN APP
# =============================================================================
app = FastAPI(title="Modal Gateway - Unified Server", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# HEALTH ENDPOINTS
# =============================================================================
@app.get("/")
async def root():
    return {"message": "Modal Gateway - Unified Server", "status": "running", "port": PORT}

@app.get("/health")
async def health():
    return {"status": "ok", "services": ["slm", "llm", "rag"]}

@app.get("/slm/health")
async def slm_health():
    return {"status": "ok", "service": "SLM Backend"}

@app.get("/llm/health")
async def llm_health():
    return {"status": "ok", "service": "LLM Backend (OpenAI)"}

@app.get("/rag/health")
async def rag_health():
    return {"status": "ok", "service": "RAG Backend"}

# =============================================================================
# SIMPLE SUPABASE CLIENT
# =============================================================================
class SimpleSupabaseClient:
    def __init__(self, url, key):
        self.url = url
        self.headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation"
        }
    
    def table(self, name):
        return SimpleSupabaseQuery(self.url, dict(self.headers), name)
    
    def rpc(self, name, params):
        url = f"{self.url}/rest/v1/rpc/{name}"
        resp = requests.post(url, headers=self.headers, json=params)
        if resp.status_code == 200:
            return type('Response', (), {'data': resp.json()})()
        return type('Response', (), {'data': []})()

class SimpleSupabaseQuery:
    def __init__(self, base_url, headers, table):
        self.url = f"{base_url}/rest/v1/{table}"
        self.headers = headers
        self.params = {}
        self.method = "GET"
        self.json_data = None

    def select(self, *columns):
        self.method = "GET"
        cols = ",".join(columns) if columns else "*"
        self.params["select"] = cols
        return self

    def eq(self, column, value):
        self.params[f"{column}"] = f"eq.{value}"
        return self

    def neq(self, column, value):
        self.params[f"{column}"] = f"neq.{value}"
        return self

    def ilike(self, column, value):
        self.params[f"{column}"] = f"ilike.{value}"
        return self

    def limit(self, count):
        self.headers["Range-Unit"] = "items"
        self.headers["Range"] = f"0-{count-1}"
        self.params["limit"] = count
        return self

    def order(self, column, desc=False):
        direction = "desc" if desc else "asc"
        self.params["order"] = f"{column}.{direction}"
        return self

    def insert(self, data):
        self.method = "POST"
        self.json_data = data
        self.headers["Prefer"] = "return=representation"
        return self

    def update(self, data):
        self.method = "PATCH"
        self.json_data = data
        self.headers["Prefer"] = "return=representation"
        return self

    def execute(self):
        try:
            if self.method == "GET":
                resp = requests.get(self.url, headers=self.headers, params=self.params)
            elif self.method == "POST":
                resp = requests.post(self.url, headers=self.headers, json=self.json_data, params=self.params)
            elif self.method == "PATCH":
                resp = requests.patch(self.url, headers=self.headers, json=self.json_data, params=self.params)
            
            if resp.status_code >= 400:
                try:
                    err = resp.json()
                    err_msg = err.get('message', err.get('details', resp.text))
                except:
                    err_msg = resp.text
                return type('Response', (), {'data': None, 'error': err_msg, 'status_code': resp.status_code})()
            
            return type('Response', (), {'data': resp.json(), 'error': None, 'status_code': resp.status_code})()
        except Exception as e:
            logger.error(f"Supabase Client Error: {e}")
            return type('Response', (), {'data': None, 'error': str(e), 'status_code': 500})()

supabase = SimpleSupabaseClient(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

# =============================================================================
# SLM ENDPOINTS (Main Chatbot)
# =============================================================================
class SLMQueryRequest(BaseModel):
    query: str
    user_id: str
    user_role: str = "employee"
    project_id: Optional[str] = None
    org_id: Optional[str] = None
    team_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    is_confirmed: bool = False
    pending_action: Optional[str] = None
    pending_params: Optional[Dict[str, Any]] = None
    forced_action: Optional[str] = None
    rag_content: Optional[str] = None
    rag_source: Optional[str] = None

class SLMQueryResponse(BaseModel):
    response: str
    action: Optional[str] = None
    data: Optional[Dict[str, Any]] = None

@app.post("/slm/chat")
async def slm_chat(request: SLMQueryRequest):
    """Main SLM chatbot endpoint"""
    try:
        query = request.query
        user_id = request.user_id
        org_id = request.org_id
        project_id = request.project_id
        user_role = request.user_role or "consultant"
        
        # --- 0. EXTRACT CONTEXT (Double Safety) ---
        if request.context:
            if not user_id: user_id = request.context.get("user_id")
            if not org_id: org_id = request.context.get("org_id")
            if not project_id: project_id = request.context.get("project_id")
            if not user_role: user_role = request.context.get("role") or "consultant"

        # =========================================================================
        # INTENT LOCKING: PERSONALIZED BY ROLE & DASHBOARD CONTEXT
        # =========================================================================
        system_prompt = f"""You are a professional workplace assistant for TalentOps. 
        Your primary goal is to parse user intents, score your confidence (0-100), and route them to specific database actions (SLM).
        
        RULES:
        1. Never guess. If purpose is unclear, set low confidence.
        2. Input is case-insensitive and should tolerate typos/informal language.
        3. Score intent confidence (0-100). Confidence < 70 will trigger clarification.
        4. Detect ONLY ONE primary action at a time.
        
        ACTION SCHEMAS (STRICT KEYS):
        - "clock_in" / "clock_out": {{}}
        - "apply_leave": {{"type": "sick/casual", "start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD", "reason": "text"}}
        - "assign_task": {{"title": "text", "assignee_name": "text", "priority": "low/medium/high", "due_date": "YYYY-MM-DD", "description": "optional text"}}
        - "update_task_status": {{"title": "text", "status": "completed/in_progress/pending"}}
        - "post_announcement": {{"title": "text", "content": "text", "event_for": "everyone/specific group"}}
        - "create_event": {{"title": "text", "start_date": "YYYY-MM-DD", "description": "text"}}
        - "get_tasks": {{"filter": "completed/pending/my/team"}}
        - "get_leave_balance": {{}}

        Return ONLY a valid JSON object:
        {{
            "action": "action_name",
            "confidence": 0-100,
            "reasoning": "brief explanation",
            "parameters": {{ "key": "value" }},
            "is_ambiguous": true/false
        }}
        No explanation. STRICT JSON ONLY."""
        
        response = together_client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        ai_response = response.choices[0].message.content
        
        # Try to parse JSON from response
        action = request.forced_action
        params = request.pending_params or {}
        confidence = 100
        
        if not action:
            try:
                json_match = re.search(r'\{.*\}', ai_response, re.DOTALL)
                if json_match:
                    intent_json = json.loads(json_match.group())
                    action = intent_json.get("action", "chat")
                    params = intent_json.get("parameters", {})
                    # Normalization: Lowercase all parameter keys
                    params = {k.lower(): v for k, v in params.items()}
                    confidence = intent_json.get("confidence", 100)
                    
                    logger.info(f"Parsed Action: {action} with Params: {params}")
                    
                    # --- CONFIDENCE THRESHOLD (Requirement 4) ---
                    if confidence < 70:
                        return SLMQueryResponse(
                            response="I'm not quite sure I understood that correctly. Could you please clarify what you'd like me to do?",
                            action="ask_clarification",
                            data=intent_json
                        )
                else:
                    action = "chat"
                    params = {}
                    confidence = 0 # No JSON found, low confidence
            except json.JSONDecodeError:
                action = "chat"
                params = {}
                confidence = 0 # Invalid JSON, low confidence
            except Exception as e:
                logger.error(f"Error parsing AI response JSON: {e}")
                action = "chat"
                params = {}
                confidence = 0

        data_context = "No additional data available for this request."
        
        # --- REAL DATABASE ACTIONS (MUTATIONS) ---
        mutations = ["clock_in", "clock_out", "apply_leave", "post_announcement", "assign_task", "update_task_status", "create_event", "update_event", "delete_event"]
        
        if action in mutations:
            # --- DIRECT EXECUTION (Updated per User Request) ---
            try:
                today = datetime.now().strftime("%Y-%m-%d")
                now_time = datetime.now().strftime("%H:%M:%S")
                
                if action == "clock_in":
                    # Check if already clocked in today
                    check = supabase.table("attendance").select("id").eq("employee_id", user_id).eq("date", today).execute()
                    if not check.data:
                        res = supabase.table("attendance").insert({
                            "employee_id": user_id,
                            "date": today,
                            "clock_in": now_time,
                            "org_id": request.org_id
                        }).execute()
                        data_context = f"SUCCESS: Clocked in at {now_time} on {today}."
                    else:
                        data_context = f"ERROR: You are already clocked in for today ({today})."

                elif action == "clock_out":
                    res = supabase.table("attendance").update({"clock_out": now_time}).eq("employee_id", user_id).eq("date", today).execute()
                    if res.data:
                        data_context = f"SUCCESS: Clocked out at {now_time}."
                    else:
                        data_context = "ERROR: No clock-in record found for today. Please clock in first."

                elif action == "apply_leave":
                    leave_data = {
                        "employee_id": user_id,
                        "from_date": params.get("from_date") or params.get("start_date") or today,
                        "to_date": params.get("to_date") or params.get("end_date") or today,
                        "reason": f"{params.get('type', 'Casual')}: {params.get('reason', 'Applied via Chat')}",
                        "status": "pending",
                        "org_id": request.org_id,
                        "team_id": request.team_id
                    }
                    res = supabase.table("leaves").insert(leave_data).execute()
                    if res.data:
                        data_context = f"SUCCESS: Leave request submitted from {leave_data['from_date']} to {leave_data['to_date']}."
                    else:
                        data_context = "ERROR: Failed to submit leave request."

                elif action in ["post_announcement", "create_event"]:
                    # Gap 17: Role-Based Visibility
                    is_privileged = request.user_role.lower() in ["executive", "manager", "admin"]
                    
                    target_audience = "all"
                    target_employees = []
                    
                    if not is_privileged:
                        target_audience = "employee"
                        # Fetch teammates from the current project
                        if request.project_id:
                            logger.info(f"📍 VISIBILITY: Scoping to project {request.project_id} members")
                            m_res = supabase.table("project_members").select("user_id").eq("project_id", request.project_id).execute()
                            target_employees = [m["user_id"] for m in m_res.data] if m_res.data else []
                        
                        if not target_employees:
                            target_employees = [user_id] # Default to self if no project found

                    ann_data = {
                        "title": params.get("title") or params.get("headline") or ("New Event" if action == "create_event" else "Announcement"),
                        "message": params.get("content") or params.get("message") or params.get("description") or "",
                        "event_for": target_audience,
                        "employees": target_employees,
                        "org_id": request.org_id,
                        "created_at": datetime.now().isoformat(),
                        "event_date": params.get("event_date") or params.get("start_date") or today,
                        "event_time": params.get("event_time") or params.get("start_time", "").split("T")[-1] if "T" in params.get("start_time", "") else now_time,
                        "location": params.get("location") or "Broadcast"
                    }
                    
                    # Clean up: remove time if it's a full ISO string
                    if ann_data["event_date"] and "T" in ann_data["event_date"]:
                        ann_data["event_date"] = ann_data["event_date"].split("T")[0]
                    
                    res = supabase.table("announcements").insert(ann_data).execute()
                    if res.data:
                        label = "Event" if action == "create_event" else "Announcement"
                        data_context = f"SUCCESS: {label} '{ann_data['title']}' has been posted to {'everyone' if target_audience == 'all' else 'your team'}."
                    else:
                        data_context = f"ERROR: Failed to post {action}."
                
                elif action == "assign_task":
                    a_name = params.get("assignee_name") or params.get("user_name")
                    target_user_id = params.get("user_id") or params.get("assignee_id")
                    
                    # USER LOOKUP: If we have a name but no ID, search profiles
                    if a_name and not target_user_id:
                        logger.info(f"Looking up user ID for name: {a_name}")
                        u_res = supabase.table("profiles").select("id, full_name").ilike("full_name", f"%{a_name}%").eq("org_id", request.org_id).execute()
                        if u_res.data:
                            target_user_id = u_res.data[0]["id"]
                            a_name = u_res.data[0]["full_name"]
                            logger.info(f"Found user: {a_name} ({target_user_id})")
                    
                    # Fallback to self ONLY if no target was mentioned at all
                    if not target_user_id and not a_name:
                        target_user_id = user_id
                        a_name = "Self"

                    if target_user_id:
                        task_data = {
                            "title": params.get("title") or "New Task",
                            "description": params.get("description") or f"Assigned via Chat",
                            "assigned_to": target_user_id,
                            "assigned_to_name": a_name or "Team Member",
                            "assigned_by": user_id,
                            "assigned_by_name": request.context.get("name") if request.context else "Manager",
                            "status": "pending",
                            "priority": params.get("priority", "medium"),
                            "due_date": params.get("due_date"),
                            "org_id": org_id or request.org_id,
                            "project_id": project_id or request.project_id,
                            "allocated_hours": 8,
                            "lifecycle_state": "requirement_refiner",
                            "sub_state": "in_progress"
                        }
                        try:
                            res = supabase.table("tasks").insert(task_data).execute()
                            if res.data:
                                data_context = f"SUCCESS: Task '{task_data['title']}' has been assigned to {a_name}."
                            else:
                                err_info = getattr(res, 'error', 'Unknown database error')
                                data_context = f"ERROR: Database rejected the request. Details: {err_info}.\n\nHELP: To ensure success, please include the task title and assignee name clearly. Example: 'Assign task [Title] to [Name] with priority [High/Medium] and deadline [Date/Next Monday]'."
                        except Exception as e:
                            logger.error(f"Supabase Insert Error: {e}")
                            data_context = f"ERROR: Database rejected the task assignment. Technical Reason: {str(e)}"
                    else:
                        data_context = f"ERROR: I couldn't find a user named '{a_name}' to assign the task to in this organization.\n\nHELP: Try using the teammate's full name as it appears in the system."

                elif action == "update_task_status":
                    t_title = params.get("title") or params.get("task_name")
                    new_status = params.get("status") or "completed"
                    if t_title:
                        # Find task by title
                        find_res = supabase.table("tasks").select("id").ilike("title", f"%{t_title}%").eq("org_id", request.org_id).execute()
                        if find_res.data:
                            task_id = find_res.data[0]["id"]
                            res = supabase.table("tasks").update({"status": new_status}).eq("id", task_id).execute()
                            data_context = f"SUCCESS: Status of task '{t_title}' updated to {new_status}."
                        else:
                            data_context = f"ERROR: Could not find any task matching '{t_title}'."
                    else:
                        data_context = "ERROR: No task title provided for status update."

                elif action == "update_event":
                    event_id = params.get("event_id")
                    event_title = params.get("title")
                    update_data = {k: v for k, v in params.items() if k in ["title", "description", "start_time", "end_time", "location", "status"]}
                    
                    if event_id:
                        res = supabase.table("events").update(update_data).eq("id", event_id).execute()
                    elif event_title:
                        find_res = supabase.table("events").select("id").ilike("title", f"%{event_title}%").eq("org_id", request.org_id).execute()
                        if find_res.data:
                            event_id = find_res.data[0]["id"]
                            res = supabase.table("events").update(update_data).eq("id", event_id).execute()
                        else:
                            data_context = f"ERROR: Could not find any event matching '{event_title}' to update."
                            res = None
                    else:
                        data_context = "ERROR: No event ID or title provided for update."
                        res = None

                    if res and res.data:
                        data_context = f"SUCCESS: Event '{event_title or event_id}' updated."
                    elif res: # res exists but data is empty, implies no match or other issue
                        data_context = f"ERROR: Failed to update event '{event_title or event_id}'. It might not exist or you lack permissions."

                elif action == "delete_event":
                    event_id = params.get("event_id")
                    event_title = params.get("title")
                    
                    if event_id:
                        res = supabase.table("events").delete().eq("id", event_id).execute()
                    elif event_title:
                        find_res = supabase.table("events").select("id").ilike("title", f"%{event_title}%").eq("org_id", request.org_id).execute()
                        if find_res.data:
                            event_id = find_res.data[0]["id"]
                            res = supabase.table("events").delete().eq("id", event_id).execute()
                        else:
                            data_context = f"ERROR: Could not find any event matching '{event_title}' to delete."
                            res = None
                    else:
                        data_context = "ERROR: No event ID or title provided for deletion."
                        res = None

                    if res and res.data:
                        data_context = f"SUCCESS: Event '{event_title or event_id}' deleted."
                    elif res:
                        data_context = f"ERROR: Failed to delete event '{event_title or event_id}'. It might not exist or you lack permissions."
                
            except Exception as e:
                logger.error(f"Error performing {action}: {e}")
                data_context = f"ERROR: Failed to perform {action} due to a system error."

        # --- DATA FETCHING (Enhanced for ALL Roles) ---
        elif action == "get_tasks":
            try:
                t_query = supabase.table("tasks").select("title, status, due_date, assigned_to_name")
                
                # Identify if the user is asking about themselves vs the team
                team_triggers = ["team", "everyone", "all employees", "all workers", "project tasks", "member tasks", "tasks of", "task of", "assigned to", "who is working on"]
                is_personal_query = any(w in query.lower() for w in ["my", " me", " i "])
                is_team_intent = any(w in query.lower() for w in team_triggers)
                
                # Role-based restriction: Only managers/executives can see team data
                is_privileged = request.user_role.lower() in ["executive", "manager", "admin"]
                
                if is_personal_query or not is_privileged:
                    # STRICT FILTER: Show only the current user's tasks
                    logger.info(f"📍 FILTERING: Showing personal tasks for user_id: {user_id}")
                    t_query = t_query.eq("assigned_to", user_id)
                elif is_team_intent and is_privileged:
                    # ALLOW TEAM VIEW: Only for managers/executives
                    logger.info(f"📍 FILTERING: Showing team/project tasks for project_id: {request.project_id}")
                    if request.project_id:
                        t_query = t_query.eq("project_id", request.project_id)

                # Filter completed unless asked
                if "completed" not in query.lower() and "history" not in query.lower():
                    # t_query = t_query.neq("status", "Completed") 
                    # Do python filtering instead for safety
                    pass
                    
                tasks = t_query.limit(100).execute().data
                
                # Python-side filtering for robustness
                filtered_tasks = []
                target_name_lower = None
                
                for t in tasks:
                    s = str(t.get('status', '')).lower()
                    
                    # 1. Filter Completed
                    # SHOW ALL if query contains: "completed", "history", "total", "all", "count"
                    show_all = any(w in query.lower() for w in ["completed", "history", "total", "all", "count"])
                    
                    if not show_all:
                        if s == 'completed':
                            continue
                            
                    filtered_tasks.append(t)
                
                if filtered_tasks:
                    # Format with Assignee Name for managers
                    task_list = "\n".join([f"- {t.get('title')} (Status: {t.get('status')}, Due: {t.get('due_date')}, Assigned: {t.get('assigned_to_name') or 'Unassigned'})" for t in filtered_tasks])
                    data_context = f"Here are the tasks found in the database:\n{task_list}"
                else:
                    data_context = "No tasks found matching the criteria."
            except Exception as e:
                data_context = f"Error fetching tasks: {e}"

        # 2. TEAMS / MEMBERS (New)
        elif action == "get_team_members":
            try:
                if request.project_id:
                    # Join project_members with profiles to get names
                    tm_query = supabase.table("project_members").select("user_id, profiles(full_name, role, email)").eq("project_id", request.project_id)
                    members = tm_query.execute().data
                    
                    if members:
                        m_list = []
                        for m in members:
                            profile = m.get("profiles")
                            if profile:
                                name = profile.get("full_name") or "Unknown"
                                role = profile.get("role") or "Member"
                                m_list.append(f"- {name} ({role})")
                        
                        data_context = f"Here are the team members in this project:\n" + "\n".join(m_list)
                    else:
                        data_context = "No team members found for this project."
                else:
                    data_context = "I couldn't identify your project context to fetch team members."
            except Exception as e:
                data_context = f"Error fetching team members: {e}"

        # 3. ATTENDANCE
        elif action == "get_attendance":
            try:
                a_query = supabase.table("attendance").select("*")
                # Similar manager logic could apply here, but keeping simple for now
                if "team" not in query.lower():
                     a_query = a_query.eq("employee_id", user_id)
                
                recs = a_query.order("date", desc=True).limit(100).execute().data
                
                if recs:
                    present_count = len([r for r in recs if r.get('clock_in')])
                    att_list = "\n".join([f"- {r.get('date')}: In {r.get('clock_in')}, Out {r.get('clock_out') or 'Still In'}" for r in recs[:10]])
                    data_context = f"ATTENDANCE_SUMMARY:\n- Total Days Present: {present_count}\n\nRecent History:\n{att_list}"
                else:
                    data_context = "No attendance records found."
            except Exception as e:
                data_context = f"Error fetching attendance: {e}"

        # 4. HIRING / JOBS (New)
        elif action in ["get_hiring_overview", "get_jobs", "get_candidates"]:
            # Basic dummy data for simulation testing
            if action == "get_hiring_overview":
                data_context = "Hiring Pipeline: 12 Active Jobs, 45 Candidates in Review, 5 Interiews today."
            elif action == "get_jobs":
                data_context = "Active Jobs: Senior React dev, HR Specialist, Project Manager."
            else:
                data_context = "Top Candidates: Alice (Senior Dev), Bob (Designer)."
 
        # 3. LEAVES & BALANCE (Enhanced)
        elif action in ["get_pending_leaves", "get_leave_balance"]:
            try:
                # Always fetch profile balance first for context
                p_resp = supabase.table("profiles").select("leaves_remaining, monthly_leave_quota, leaves_taken_this_month").eq("id", user_id).execute()
                profile = p_resp.data[0] if p_resp.data else None
                logger.info(f"📊 Profile fetched for {user_id}: {profile}")
                
                # Fetch leave requests
                l_query = supabase.table("leaves").select("from_date, to_date, reason, status, employee_id")
                
                if "team" not in query.lower() and "everyone" not in query.lower():
                    l_query = l_query.eq("employee_id", user_id)
                
                leaves = l_query.order("from_date", desc=True).limit(10).execute().data
                
                # Format Balance (Very Explicit for LLM)
                balance_str = ""
                if profile:
                    rem = profile.get('leaves_remaining', 0)
                    quota = profile.get('monthly_leave_quota', 0)
                    taken = profile.get('leaves_taken_this_month', 0)
                    balance_str = f"USER_LEAVE_BALANCE_DATA:\n- Available Allowance: {rem} days\n- Monthly Quota: {quota} days\n- Leaves Taken This Month: {taken} days\n"

                if leaves:
                    l_list = "\n".join([f"- {l.get('reason')} ({l.get('from_date')} to {l.get('to_date')}) - Status: {l.get('status')}" for l in leaves])
                    data_context = f"{balance_str}\nRECENT_LEAVE_HISTORY_DATA:\n{l_list}"
                else:
                    data_context = f"{balance_str}\nRECENT_LEAVE_HISTORY_DATA: None found."
            except Exception as e:
                data_context = f"Error fetching leaves: {e}"
        
        # 5. NOTIFICATIONS (Enhanced)
        elif action == "get_notifications":
            try:
                # Use correct column 'receiver_id' as verified from schema
                n_res = supabase.table("notifications").select("*").eq("receiver_id", user_id).order("created_at", desc=True).limit(10).execute()
                
                recs = n_res.data
                if recs:
                    n_list = []
                    for r in recs:
                        sender = r.get('sender_name') or "System"
                        msg = r.get('message') or "No content"
                        status = "Read" if r.get('is_read') else "UNREAD"
                        time = r.get('created_at', '')[:16].replace('T', ' ')
                        n_list.append(f"- [{status}] {sender}: {msg} ({time})")
                    
                    data_context = f"Here are your most recent notifications from the database:\n" + "\n".join(n_list)
                else:
                    data_context = "No notifications found for your user ID in the database."
            except Exception as e:
                logger.error(f"Error fetching notifications: {e}")
                data_context = f"Error querying notifications: {str(e)}"

        # 6. ORG HIERARCHY
        elif action == "get_org_hierarchy":
            try:
                h_res = supabase.table("profiles").select("full_name, role, job_title").order("full_name").execute()
                profiles = h_res.data
                if profiles:
                    # Grouping by role
                    hierarchy = {}
                    for p in profiles:
                        role = p.get('role', 'Other').title().replace('_', ' ')
                        if role not in hierarchy:
                            hierarchy[role] = []
                        hierarchy[role].append(f"{p.get('full_name')} ({p.get('job_title', 'N/A')})")
                    
                    h_list = []
                    # Define order
                    order = ["Executive", "Manager", "Team Lead", "Employee", "Other"]
                    for role_name in order:
                        if role_name in hierarchy:
                            h_list.append(f"**{role_name}s:**")
                            for m in hierarchy[role_name]:
                                h_list.append(f"  - {m}")
                            del hierarchy[role_name]
                    
                    # Any remaining roles
                    for role_name, members in hierarchy.items():
                        h_list.append(f"**{role_name}:**")
                        for m in members:
                            h_list.append(f"  - {m}")
                    
                    data_context = "ORGANIZATION_HIERARCHY_DATA:\n" + "\n".join(h_list)
                else:
                    data_context = "No organization structure found in the database."
            except Exception as e:
                logger.error(f"Error fetching hierarchy: {e}")
                data_context = f"Error querying organization structure: {str(e)}"

        # 7. PROJECT HIERARCHY
        elif action == "get_project_hierarchy":
            try:
                # Fetch projects, members and profiles
                p_res = supabase.table("projects").select("*").execute()
                m_res = supabase.table("project_members").select("*").execute()
                pr_res = supabase.table("profiles").select("id, full_name").execute()
                
                projects = p_res.data
                members = m_res.data
                profiles = {p['id']: p['full_name'] for p in pr_res.data}
                
                if projects:
                    p_list = []
                    for proj in projects:
                        p_name = proj.get('name', 'Unnamed Project')
                        p_list.append(f"### Project: {p_name}")
                        
                        # Get members for this project
                        p_members = [m for m in members if m['project_id'] == proj['id']]
                        
                        # Group members by role
                        role_groups = {}
                        for m in p_members:
                            r = m.get('role', 'Member').title().replace('_', ' ')
                            u_name = profiles.get(m['user_id'], "Unknown User")
                            if r not in role_groups:
                                role_groups[r] = []
                            role_groups[r].append(u_name)
                        
                        if not role_groups:
                            p_list.append("  - (No members assigned)")
                        else:
                            # Preferred order for display
                            for r_name in ["Manager", "Project Manager", "Team Lead", "Employee"]:
                                if r_name in role_groups:
                                    p_list.append(f"  **{r_name}s:**")
                                    for user in role_groups[r_name]:
                                        p_list.append(f"    - {user}")
                                    del role_groups[r_name]
                            
                            for r_name, users in role_groups.items():
                                p_list.append(f"  **{r_name}s:**")
                                for user in users:
                                    p_list.append(f"    - {user}")
                        p_list.append("") # Spacer
                    
                    data_context = "PROJECT_HIERARCHY_DATA:\n" + "\n".join(p_list)
                else:
                    data_context = "No projects found in the database."
            except Exception as e:
                logger.error(f"Error fetching project hierarchy: {e}")
                data_context = f"Error querying project structure: {str(e)}"

        # 8. EVENTS
        elif action == "get_events":
            try:
                # ... (existing event fetching logic)
                e_query = supabase.table("events").select("*")
                if request.org_id:
                    e_query = e_query.eq("org_id", request.org_id)
                if request.project_id:
                    e_query = e_query.eq("project_id", request.project_id)
                recs = e_query.order("start_time", desc=False).limit(10).execute().data
                if recs:
                    event_list = "\n".join([f"- {r.get('title')} ({r.get('start_time')} to {r.get('end_time')})" for r in recs])
                    data_context = f"Here are the upcoming events:\n{event_list}"
                else:
                    data_context = "No events found matching the criteria."
            except Exception as e:
                data_context = f"Error querying events: {str(e)}"

        # 9. DOCUMENTS (New)
        elif action == "get_project_documents":
            try:
                if request.project_id:
                    d_res = supabase.table("documents").select("title, id").eq("project_id", request.project_id).execute()
                    if d_res.data:
                        d_list = "\n".join([f"- {d.get('title')} (@{d.get('title').replace(' ', '_')})" for d in d_res.data])
                        data_context = f"The following documents are available in this project:\n{d_list}\n\nYou can ask me specific questions about them by using the @tag!"
                    else:
                        # Try org level fallback
                        d_res = supabase.table("documents").select("title, id").eq("org_id", request.org_id).execute()
                        if d_res.data:
                            d_list = "\n".join([f"- {d.get('title')} (@{d.get('title').replace(' ', '_')})" for d in d_res.data])
                            data_context = f"I found these documents for your organization:\n{d_list}"
                        else:
                            data_context = "I couldn't find any documents attached to this project or organization in the database."
                else:
                    data_context = "I couldn't identify your project context to list documents."
            except Exception as e:
                data_context = f"Error fetching documents: {e}"

        elif action == "present_rag":
            data_context = f"RAG_DOCUMENT_NAME: {request.rag_source}\nSOURCE: {request.rag_source}\nCONTENT: {request.rag_content}"

        elif action == "chat":
            data_context = params.get("llm_response") or "I am a helpful assistant. How can I assist you today? If you have questions about specific documents, please use '@document_name' to tag them!"

        elif action == "greeting":
            data_context = "The user is saying hello. Greet them professionally and offer assistance with HR, Tasks, or Documents."

        else:
            data_context = f"ACTION_DETECTED: {action}. Please respond based on the data context or offer general assistance."

        response_prompt = f"""### SYSTEM ROLE
You are the official TalentOps AI Assistant for Menthem. Your voice is professional, efficient, and helpful.

### CONTEXT FOR THIS RESPONSE
- User Role: {request.user_role}
- Relevant Data Found: {data_context}

### STRICT DELIVERY RULES
1. Provide a direct, natural response based **STRICTLY AND ONLY** on the 'Relevant Data Found' provided above.
2. **PRONOUN HANDLING**: If the user uses pronouns like "this", "it", or "tell me more about this", they are referring to the 'Relevant Data Found' (the document or database records) provided above. In these cases, provide a professional summary of that data.
3. If the 'Relevant Data Found' is empty or says "No relevant document sections were found", say: "I couldn't find any information about that in the documents provided."
4. **NEVER** use your own general knowledge to define terms or acronyms unless they are explicitly defined in the 'Relevant Data Found'.
5. DO NOT use technical labels like 'SYSTEM ROLE', 'CONTEXT', or 'DATA:'.
6. Keep the response professional, concise, and helpful.

### USER QUERY
{query}
"""
        # The CONTEXT DATA contains the result of your action (SUCCESS/ERROR) or history records found in the database.
        # 3. Respond naturally and accurately based on the data provided. 
        # 4. If you see "SUCCESS", confirm to the user that the action was completed.
        # 5. IF AND ONLY IF THERE IS NO RELEVANT DATA AT ALL in the CONTEXT DATA for the specific question, respond EXACTLY with: "NO_DATA_FOUND_IN_DB" followed by a short explanation of what you looked for.
        # 6. If you see "USER_LEAVE_BALANCE_DATA", use it to answer balance/allowance questions. """
        # if data_context:
        #     response_prompt += f"\n\nCONTEXT DATA:\n{data_context}\n\nUse this data to answer the user's question accurately."
        # else:
        #     response_prompt += "\n\nCONTEXT DATA: No specific records found in database."

        friendly_response = together_client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            messages=[
                {"role": "system", "content": response_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1, # Lowered for deterministic delivery
            max_tokens=600
        )
        
        # [CRITICAL FIX] 
        # Always return action="chat" to ensure the frontend displays the text.
        action = "chat"
            
        final_response = friendly_response.choices[0].message.content
            
        return SLMQueryResponse(
            response=final_response,
            action=action,
            data=params
        )
        
    except Exception as e:
        logger.error(f"SLM Chat Error: {e}")
        return SLMQueryResponse(
            response=f"I encountered an error processing your request. Please try again.",
            action="error",
            data={"error": str(e)}
        )

@app.get("/slm/tasks")
@app.get("/api/tasks")
async def get_tasks(user_id: Optional[str] = None):
    """Get tasks for a user"""
    try:
        query = supabase.table("tasks").select("*")
        if user_id:
            query = query.eq("assigned_to", user_id)
        result = query.limit(50).execute()
        return {"tasks": result.data, "count": len(result.data)}
    except Exception as e:
        return {"tasks": [], "error": str(e)}

@app.get("/slm/attendance")
@app.get("/api/attendance")
async def get_attendance(user_id: Optional[str] = None, date: Optional[str] = None):
    """Get attendance records"""
    try:
        query = supabase.table("attendance").select("*")
        if user_id:
            query = query.eq("employee_id", user_id)
        if date:
            query = query.eq("date", date)
        result = query.limit(50).execute()
        return {"attendance": result.data, "count": len(result.data)}
    except Exception as e:
        return {"attendance": [], "error": str(e)}

# =============================================================================
# LLM ENDPOINTS (OpenAI with Guardrails)
# =============================================================================
class LLMQueryRequest(BaseModel):
    query: str
    context: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = 0.3
    max_tokens: Optional[int] = 500
    persona: Optional[str] = "hr"

class LLMQueryResponse(BaseModel):
    answer: str
    model: str
    tokens_used: int
    persona: str


# =============================================================================
# USER CONTEXT HELPER
# =============================================================================
async def fetch_user_context(user_id: str) -> Dict[str, Any]:
    """
    Fetches comprehensive user metadata from Supabase:
    - Basic Profile (Name, Role, Email)
    - Active Project (from project_members)
    - Organization (from organization_members)
    """
    context = {
        "user_id": user_id,
        "name": "Unknown User",
        "role": "employee",
        "email": "",
        "project_id": None,
        "project_name": None,
        "org_id": None
    }
    
    try:
        # 1. Fetch Basic Profile
        # switched to 'profiles' as 'users' returned 404
        user_resp = supabase.table("profiles").select("*").eq("id", user_id).limit(1).execute()
        if user_resp.data:
            user = user_resp.data[0]
            context["name"] = user.get("full_name") or user.get("name", "User")
            context["role"] = user.get("role", "employee")
            context["email"] = user.get("email", "")
            
        # 2. Fetch Active Project
        # Assuming one active project per user for now
        proj_resp = supabase.table("project_members").select("project_id, projects(name, org_id)").eq("user_id", user_id).limit(1).execute()
        if proj_resp.data:
            membership = proj_resp.data[0]
            context["project_id"] = membership.get("project_id")
            
            # Extract joined project details
            project_details = membership.get("projects")
            if project_details:
                context["project_name"] = project_details.get("name")
                context["org_id"] = project_details.get("org_id") # Often projects are linked to orgs

        # 3. If org_id still missing, check organization_members
        if not context["org_id"]:
             org_resp = supabase.table("organization_members").select("organization_id").eq("user_id", user_id).limit(1).execute()
             if org_resp.data:
                 context["org_id"] = org_resp.data[0].get("organization_id")

        return context
        
    except Exception as e:
        logger.error(f"Error fetching user context for {user_id}: {e}")
        return context

# Load system prompt for LLM
LLM_SYSTEM_PROMPT = """You are a professional workplace assistant for TalentOps HR platform.
You help with HR-related queries, task management, attendance, leaves, and workplace policies.
Stay focused on workplace topics only. Politely decline non-work related queries.

CURRENT USER CONTEXT:
Name: {user_name}
Role: {user_role}
Project: {project_name}
"""

ORCHESTRATOR_SYSTEM_PROMPT = """You are an intelligent router for the TalentOps ecosystem.
Your job is to analyze the user's query and route it to the correct backend system.

Output strictly a JSON object: {"system": "slm" | "rag" | "llm", "reason": "short explanation"}

GUIDELINES:
1. "slm": Use for ANY live action or database query:
   - USER DATA: "my tasks", "my attendance", "my balance", "my notifications", "recent alerts".
   - TEAM/MANAGER DATA: "team tasks", "approve leave", "assign task", "team attendance", "who is in my team".
   - PERSONAL ACTIONS: "Clock me in", "Clock me out", "Apply for leave".
   - ADMINISTRATIVE: "Post announcement", "Create project", "Add user to project".
   - ORGANIZATION: "Org hierarchy", "Who is in the team", "Company structure".
   - PROJECTS: "Project hierarchy", "Project team", "Who is working on project X".
   - HIRING: "Job openings", "Candidates", "Recruitement status".
   - CRITICAL: Anything involving live database records or performing an operation.

2. "rag": Use ONLY for static document knowledge, technical specs, or manuals:
   - "What is the policy for X?", "Information from document Y", "Handbook rules", "SOP guide".
   - "Architecture details", "Technical specs", "How does the system work?", "Module documentation".
   - If the query asks for information found in documents, ALWAYS use RAG.

3. "llm": Use ONLY for general greetings or non-work casual chat.
"""

# Keywords that suggest RAG (Document & Policy Queries)
RAG_KEYWORDS = [
    "policy guide", "handbook", "procedure manual", "holiday rules", "expense policy", 
    "hr guide", "what is the policy", "regulations", "company guidelines", "sop",
    "standard operating procedure", "compliance", "code of conduct", "employee manual",
    "benefits guide", "onboarding guide", "training material", "project documentation",
    "technical specs", "requirements document", "what does the document say",
    "read the policy", "check the handbook", "according to the manual",
    "architecture", "frontend", "backend", "system design", "technical details",
    "module overview", "technical documentation"
]

# Keywords that suggest SLM (Actions & Data Queries for TalentOps)
SLM_KEYWORDS = [
    # Task Management
    "assign task", "create task", "update task", "delete task", "my tasks", "task status",
    "pending tasks", "completed tasks", "overdue tasks", "task deadline", "task priority",
    
    # Attendance & Time Tracking
    "clock in", "clock out", "my attendance", "attendance history", "mark attendance",
    "check in", "check out", "time log", "working hours", "late today", "am i late",
    
    # Leave Management
    "apply leave", "request leave", "my leaves", "leave balance", "leave allowance",
    "remaining leaves", "leave history", "cancel leave", "pending leave requests",
    "approve leave", "reject leave", "sick leave", "casual leave", "vacation",
    
    # Team & People
    "my team", "team members", "who is in my team", "team attendance", "team tasks",
    "assigned to me", "assigned to", "team lead", "manager", "colleagues",
    
    # Announcements & Communication
    "post announcement", "broadcast", "send message", "notify team", "announce",
    "create announcement", "company announcement", "notifications", "my alerts",
    "recent notifications", "what are my notifications", "show notifications",
    
    # Documents & Files
    "project documents", "show me project documents", "list files", "my documents", "what documents",
    "view documents", "available documents", "get documents", "show documents",
    
    # Projects
    "create project", "update project", "project status", "my projects", "project members",
    "add member", "remove member", "project deadline",
    
    # Hiring & Recruitment
    "hiring overview", "job openings", "candidates", "applicants", "interview schedule",
    "shortlist candidate", "recruitment status",
    
    # Performance & Reports
    "my performance", "team performance", "attendance report", "task report",
    "productivity", "kpi", "metrics",
    
    # Organization
    "org hierarchy", "org chart", "hierarchy chart", "company structure", "reporting lines",
    "who is in the company", "list all employees", "team structure",
    
    # Project Specific Hierarchy
    "project hierarchy", "project team", "who is on the project", "project structure",
    "project leads", "project members"
]

@app.post("/llm/query")
@app.post("/api/llm/query")
async def llm_query(request: LLMQueryRequest):
    """Query OpenAI LLM with guardrails"""
    try:
        messages = [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": request.query}
        ]
        
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        return LLMQueryResponse(
            answer=response.choices[0].message.content,
            model="gpt-4o-mini",
            tokens_used=response.usage.total_tokens,
            persona=request.persona or "hr"
        )
    except Exception as e:
        logger.error(f"LLM Query Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# ORCHESTRATOR (Intelligent Routing)
# =============================================================================
class OrchestratorRequest(BaseModel):
    query: str
    user_id: Optional[str] = None
    project_id: Optional[str] = None
    org_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None

@app.post("/chat")
@app.post("/orchestrate")
@app.post("/api/chatbot/query")
@app.post("/chat")
@app.post("/orchestrate")
@app.post("/api/chatbot/query")
async def orchestrate_query(request: OrchestratorRequest):
    """
    Intelligently routes the query to SLM, RAG, or LLM.
    """
    logger.info(f"\n{'='*50}")
    logger.info(f"📥 RECEIVED REQUEST FROM FRONTEND")
    logger.info(f"🔎 Query: {request.query}")
    logger.info(f"👤 User ID: {request.user_id}")
    logger.info(f"🏢 Org ID: {request.org_id}")
    logger.info(f"📂 Project ID: {request.project_id}")
    logger.info(f"📝 Context: {request.context}")
    logger.info(f"{'='*50}\n")

    try:
        # --- 0. EXTRACT CONTEXT (CRITICAL FIX) ---
        # If IDs are not top-level, check if they are inside the 'context' dictionary
        if request.context:
            if not request.user_id:
                request.user_id = request.context.get("user_id")
            if not request.project_id:
                request.project_id = request.context.get("project_id")
            if not request.org_id:
                request.org_id = request.context.get("org_id")

        # 0. Fetch User Context (Personalization)
        user_context = {}
        if request.user_id and request.user_id != 'guest':
            user_context = await fetch_user_context(request.user_id)
            logger.info(f"Loaded context for user {request.user_id}: {user_context.get('name')}")
        
        # Merge explicitly provided context
        if request.context:
            user_context.update(request.context)
            
        # Fill in missing IDs from fetching
        if not request.project_id and user_context.get("project_id"):
            request.project_id = user_context.get("project_id")
        if not request.org_id and user_context.get("org_id"):
            request.org_id = user_context.get("org_id")

        # --- 1. DETERMINISTIC ROUTING (Hard Locking) ---
        query_lower = request.query.lower()
        target_system = None
        
        # 0.1 Check for Confirmation (Requirement 9)
        is_yes = any(w in query_lower for w in ["yes", "proceed", "confirm", "do it", "sure", "ok", "okay"])
        pending_action = None
        pending_params = None
        if request.context:
            pending_action = request.context.get("pending_action")
            pending_params = request.context.get("pending_params")

        if is_yes and pending_action:
            target_system = "slm"
            logger.info(f"✅ CONFIRMED: Executing pending action [{pending_action}]")
        elif any(k in query_lower for k in RAG_KEYWORDS):
            target_system = "rag"
            logger.info("🔒 INTENT LOCKED: Routing to [rag] due to RAG Keywords.")
        elif any(k in query_lower for k in SLM_KEYWORDS):
            target_system = "slm"
            logger.info("🔒 INTENT LOCKED: Routing to [slm] due to Action Keywords.")
        elif "@" in query_lower:
            target_system = "rag"
            logger.info("🔒 INTENT LOCKED: Routing to [rag] due to @mention.")
            
        # 2. SEMANTIC ROUTING (Router LLM Fallback)
        if not target_system:
            logger.info("🤖 Routing decision delegated to Orchestrator LLM...")
            try:
                router_resp = openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
                        {"role": "user", "content": request.query}
                    ],
                    response_format={"type": "json_object"}
                )
                router_json = json.loads(router_resp.choices[0].message.content)
                target_system = router_json.get("system", "llm").lower()
                
                # Rule 5 Enforcement: REMOVED per user request
                # No longer re-routing to [llm] if @ is missing.
            except Exception as e:
                logger.error(f"Router Error: {e}")
                target_system = "llm"
            
        logger.info(f"Orchestrator routed '{request.query}' to [{target_system}]")
        
        # 2. Route to the appropriate handler
        if target_system == "slm":
            # Call SLM with full context
            slm_context = user_context.copy()
            
            # Prepare confirmation flags
            is_confirmed = False
            p_action = None
            p_params = None
            
            if is_yes and pending_action:
                is_confirmed = True
                p_action = pending_action
                p_params = pending_params
                # We also need to pass the original query if we want to re-parse, 
                # but better to use the pending action name directly.
                # If we are confirming, the "query" can be "yes", so we need to pass the pending intent.
                query_to_send = f"Perform {pending_action} with {json.dumps(pending_params)}"
            else:
                query_to_send = request.query

            slm_req = SLMQueryRequest(
                query=query_to_send,
                user_id=request.user_id,
                project_id=request.project_id,
                org_id=request.org_id,
                user_role=user_context.get("role", "employee"), 
                context=slm_context,
                is_confirmed=is_confirmed,
                pending_action=p_action,
                pending_params=p_params
            )
            slm_resp = await slm_chat(slm_req)
            
            # Add feedback request to action responses (Requirement 14)
            if slm_resp.action in ["chat", "success"]:
                slm_resp.response += "\n\n*Was this what you wanted?*"
                
            return slm_resp
            
            # slm_text = slm_resp.response if hasattr(slm_resp, 'response') else str(slm_resp)
            
            # # --- HYBRID FALLBACK ---
            # # If SLM says "NO_DATA_FOUND_IN_DB" and the query might be document-related, try RAG
            # if "NO_DATA_FOUND_IN_DB" in slm_text:
            #     logger.info("⚠️ SLM returned NO_DATA. Attempting RAG fallback...")
            #     if request.org_id:
            #         rag_req = RAGQueryRequest(
            #             question=request.query,
            #             org_id=request.org_id,
            #             project_id=request.project_id
            #         )
            #         rag_resp = await rag_query(rag_req)
                    
            #         # If RAG found something meaningful (simple heuristic)
            #         if rag_resp and "answer" in rag_resp and len(rag_resp["answer"]) > 50:
            #              logger.info("✅ RAG fallback SUCCESSFUL.")
            #              return {
            #                 "system": "rag-fallback",
            #                 "response": rag_resp.get("answer"),
            #                 "sources": rag_resp.get("sources"),
            #                 "action": "chat"
            #              }
            
            # result = {
            #     "system": "slm",
            #     "response": slm_text, 
            #     "action": "chat" 
            # }
            
            # logger.info(f"📤 SENDING RESPONSE TO FRONTEND: {result}")
            # return result

        elif target_system == "rag":
            # Extract document name from @mention
            doc_name = "general"
            if "@" in query_lower:
                parts = query_lower.split("@")
                if len(parts) > 1:
                    doc_name = parts[1].split()[0]

            rag_req = RAGQueryRequest(
                question=request.query,
                org_id=request.org_id,
                project_id=request.project_id
            )
            rag_resp = await rag_query(rag_req)
            
            # REQUIREMENT 0: SLM delivers the answer
            logger.info(f"🔍 RAG Answer received: {len(rag_resp.get('answer', ''))} chars. Sources: {rag_resp.get('sources')}")
            
            slm_context = user_context.copy()
            cleaned_query = re.sub(r'@[a-zA-Z0-9_]+', '', request.query).strip()
            
            slm_req = SLMQueryRequest(
                query=cleaned_query,
                user_id=request.user_id,
                project_id=request.project_id,
                org_id=request.org_id,
                user_role=user_context.get("role", "employee"), 
                context=slm_context,
                forced_action="present_rag",
                rag_content=rag_resp.get("answer"),
                rag_source=", ".join(rag_resp.get("sources", [])) if rag_resp.get("sources") else "Database"
            )
            return await slm_chat(slm_req)
            
        else:
            # Call LLM for Guardrails/Domain knowledge
            personalized_prompt = LLM_SYSTEM_PROMPT.format(
                user_name=user_context.get("name", "User"),
                user_role=user_context.get("role", "employee"),
                project_name=user_context.get("project_name", "None")
            )
            
            messages = [
                {"role": "system", "content": personalized_prompt},
                {"role": "user", "content": request.query}
            ]
            
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.3
            )
            llm_text = response.choices[0].message.content

            # REQUIREMENT 0: SLM delivers the answer
            slm_context = user_context.copy()
            slm_req = SLMQueryRequest(
                query=request.query,
                user_id=request.user_id,
                project_id=request.project_id,
                org_id=request.org_id,
                user_role=user_context.get("role", "employee"), 
                context=slm_context,
                forced_action="chat",
                pending_params={"llm_response": llm_text} # Pass LLM text as parameter
            )
            
            # In slm_chat, if action is "chat", it will look at context for answer
            # We should update slm_chat's chat handler to use this.
            return await slm_chat(slm_req)

    except Exception as e:
        logger.error(f"Orchestrator Error: {e}")
        return {"system": "error", "response": f"I encountered an error trying to process that: {str(e)}"}


# =============================================================================
# RAG ENDPOINTS (Document Ingestion & Query)
# =============================================================================
class RAGIngestRequest(BaseModel):
    doc_id: Optional[str] = None
    org_id: Optional[str] = None
    project_id: Optional[str] = None
    text: Optional[str] = ""
    file_url: Optional[str] = None
    metadata: Dict[str, Any] = {}

class RAGQueryRequest(BaseModel):
    question: str
    org_id: str
    project_id: Optional[str] = None

def chunk_text(text: str, chunk_size=500, overlap=50) -> List[str]:
    """Split text into overlapping chunks"""
    words = text.split()
    if not words:
        return []
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Get embeddings using OpenAI"""
    clean_texts = [t.replace("\n", " ") for t in texts]
    if not clean_texts:
        return []
    try:
        resp = openai_client.embeddings.create(input=clean_texts, model="text-embedding-3-small")
        return [d.embedding for d in resp.data]
    except Exception as e:
        logger.error(f"Embedding Error: {e}")
        return []

def parse_file_from_url(url: str) -> str:
    """Supports PDF, DOCX, TXT"""
    if not url: return ""
    try:
        logger.info(f"Downloading for RAG: {url}")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        
        content_type = resp.headers.get('Content-Type', '').lower()
        url_lower = url.lower()
        file_stream = io.BytesIO(resp.content)

        if url_lower.endswith('.pdf') or 'pdf' in content_type:
            reader = PyPDF2.PdfReader(file_stream)
            text = ""
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
            return text
        
        elif url_lower.endswith('.docx') or 'wordprocessingml' in content_type:
            if DocxDocument is None:
                logger.warning("python-docx not installed. Skipping DOCX.")
                return ""
            doc = DocxDocument(file_stream)
            return "\n".join([p.text for p in doc.paragraphs])
            
        else:
            try:
                return resp.content.decode('utf-8')
            except:
                return resp.content.decode('latin-1', errors='ignore')
    except Exception as e:
        logger.error(f"File Parse Error: {e}")
        return ""

@app.post("/rag/ingest")
@app.post("/docs/ingest")
async def rag_ingest(request: RAGIngestRequest):
    """Ingest document for RAG"""
    try:
        doc_id = request.doc_id or request.metadata.get('doc_id')
        org_id = request.org_id or request.metadata.get('org_id')
        project_id = request.project_id or request.metadata.get('project_id')
        
        if not org_id or not doc_id:
            return {"success": False, "message": "Missing org_id or doc_id"}
        
        # 1. Extract text from URL if provided
        file_text = ""
        if request.file_url:
            file_text = parse_file_from_url(request.file_url)
            
        full_text = (request.text or "") + "\n\n" + file_text
        full_text = full_text.strip()
        
        if len(full_text) < 5:
            return {"success": False, "message": "Text content too short or empty mapping"}
        
        # 2. Upsert parent document in 'documents' table
        try:
             supabase.table("documents").insert({
                 "id": doc_id,
                 "org_id": org_id,
                 "project_id": project_id,
                 "title": request.metadata.get("title", "Uploaded Document")
             }).execute()
        except Exception as e:
             # Might fail if already exists, that's fine
             logger.info(f"Note: Document parent entry check: {e}")

        # 3. Chunk and embed
        chunks = chunk_text(full_text)
        embeddings = get_embeddings(chunks)
        
        if not chunks or not embeddings:
            return {"success": False, "message": "Failed to process document"}
        
        # Store in Supabase
        records = []
        for i, chunk in enumerate(chunks):
            records.append({
                "document_id": doc_id,
                "org_id": org_id,
                "project_id": project_id,
                "content": chunk,
                "embedding": embeddings[i]
            })
            
        # Bulk insert
        resp = supabase.table("document_chunks").insert(records).execute()
        
        return {
            "success": True, 
            "chunks": len(chunks), 
            "message": f"Processed and stored {len(chunks)} chunks"
        }
        
    except Exception as e:
        logger.error(f"RAG Ingest Error: {e}")
        return {"success": False, "message": str(e)}

@app.post("/rag/query")
@app.post("/query")
async def rag_query(request: RAGQueryRequest):
    """Query RAG system"""
    try:
        # 1. Fetch Document Metadata for title matching and precise filtering
        doc_filters = {}
        all_doc_map = {}
        try:
            url = f"{SUPABASE_URL}/rest/v1/documents?org_id=eq.{request.org_id}&select=id,title"
            r = requests.get(url, headers={"apikey": SUPABASE_SERVICE_ROLE_KEY, "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}"})
            if r.status_code == 200:
                all_docs = r.json()
                # Sort by title length descending to match longest (most specific) title first
                all_docs.sort(key=lambda x: len(x.get('title', '')), reverse=True)
                
                q_norm = re.sub(r'[^a-z0-9]', '', request.question.lower())
                logger.info(f"🔍 Normalized Query for Matching: {q_norm}")
                for d in all_docs:
                    title = d.get('title', '')
                    t_id = d.get('id')
                    all_doc_map[t_id] = title
                    t_norm = re.sub(r'[^a-z0-9]', '', title.lower())
                    
                    if t_norm and t_norm in q_norm:
                        doc_filters["document_id"] = t_id
                        logger.info(f"🎯 MATCH FOUND: '{title}' ({t_id}) matched via '{t_norm}'")
                        break 
                if not doc_filters.get("document_id"):
                    logger.warning(f"❌ NO DOCUMENT MATCH FOUND for query: {request.question}")
        except Exception as e:
            logger.error(f"Error fetching existing doc metadata: {e}")

        # 2. Strategy: Direct Fetch vs Vector Search
        target_doc_id = doc_filters.get("document_id")
        final_matches = []
        
        if target_doc_id:
            logger.info(f"Directly fetching chunks for Document: {target_doc_id}")
            # Fetch all chunks for this specific document
            url = f"{SUPABASE_URL}/rest/v1/document_chunks?document_id=eq.{target_doc_id}&select=content,document_id"
            r = requests.get(url, headers={"apikey": SUPABASE_SERVICE_ROLE_KEY, "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}"})
            if r.status_code == 200:
                chunks = r.json()
                logger.info(f"Retrieved {len(chunks)} shards from document {target_doc_id}")
                for c in chunks:
                    final_matches.append({
                        "id": c.get('document_id'),
                        "content": c.get('content')
                    })
            
        # If no specific doc was mentioned OR direct fetch failed, use Vector Search
        if not final_matches:
            q_emb = get_embeddings([request.question])
            if q_emb:
                query_vector = q_emb[0]
                params = {
                    "query_embedding": query_vector,
                    "match_threshold": 0.01, 
                    "match_count": 20,
                    "filter": {"org_id": request.org_id}
                }
                rpc_resp = supabase.rpc("match_documents", params)
                matches = rpc_resp.data if rpc_resp.data else []
                for m in matches:
                    final_matches.append({
                        "id": m.get('id'), # In RPC result, 'id' is the parent document ID
                        "content": m.get('content')
                    })
            else:
                return {"answer": "Failed to generate embedding", "sources": []}

        # 4. Format context with titles
        context_text = ""
        unique_sources = []
        
        # Limit to 15 chunks to avoid overwhelming context window
        for item in final_matches[:15]:
            d_id = item.get('id')
            title = all_doc_map.get(d_id, "Unknown Document")
            context_text += f"---\n[SOURCE: {title}]\n{item.get('content', '')}\n"
            unique_sources.append(title)
            
        if not context_text:
            context_text = "No relevant document sections were found in the database."

        # 5. Return Raw Context for SLM Delivery (Requirement 0)
        return {
            "answer": context_text,
            "sources": sorted(list(set(unique_sources)))
        }
        
    except Exception as e:
        logger.error(f"RAG Query Error: {e}")
        return {"answer": "Error processing query", "sources": [], "error": str(e)}

# =============================================================================
# STARTUP
# =============================================================================
@app.on_event("startup")
async def startup():
    logger.info("=" * 60)
    logger.info("Modal Gateway - Unified Server v2.0")
    logger.info(f"Running on port {PORT}")
    logger.info("=" * 60)
    logger.info("Available endpoints:")
    logger.info("  GET  /              - Root")
    logger.info("  GET  /health        - Health check")
    logger.info("  POST /slm/chat      - SLM Chatbot")
    logger.info("  POST /llm/query     - OpenAI LLM")
    logger.info("  POST /rag/query     - RAG Query")
    logger.info("  POST /rag/ingest    - RAG Ingest")
    logger.info("=" * 60)

if __name__ == "__main__":
    print("=" * 60)
    print("Modal Gateway - Unified Server v2.0")
    print(f"Starting on http://0.0.0.0:{PORT}")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=PORT)
