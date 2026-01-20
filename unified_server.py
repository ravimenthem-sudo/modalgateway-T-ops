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

supabase = SimpleSupabaseClient(SUPABASE_URL, SUPABASE_KEY)

# =============================================================================
# SLM ENDPOINTS (Main Chatbot)
# =============================================================================
class SLMQueryRequest(BaseModel):
    query: str
    user_id: Optional[str] = None
    user_role: Optional[str] = "consultant"
    team_id: Optional[str] = None
    project_id: Optional[str] = None
    org_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None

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
        Your primary goal is to parse user intents and route them to specific database actions (SLM).
        
        SUPPORTED ACTIONS:
        - Attendance: "clock_in", "clock_out", "get_attendance"
        - Leaves: "apply_leave", "delete_leave", "get_leaves", "get_leave_balance"
        - Tasks: "get_tasks", "assign_task" (Parameters: title, assignee_name, description, priority, due_date), "update_task_status" (Parameters: title, status)
        - Team: "get_team_members", "approve_leave", "reject_leave"
        - Hiring (Executive/HR): "get_hiring_overview", "get_jobs", "get_candidates"
        - Projects: "create_project", "update_project_status", "add_member", "remove_member"
        - Announcements: "post_announcement" (Parameters: headline, target_audience, content)
        - General: "greeting", "chat" (General conversation)

        CONTEXT:
        - Current User Role: {user_role}
        - Current Dashboard Module: {request.context.get("module") if request.context else "unknown"}
        
        GUIDE FOR USERS:
        If you are unable to perform an action or if the user asks for help, show them how to write the request correctly.
        Example for Task Assignment: 
        "Assign a task 'Update Documentation' to Ramu Test with priority high and deadline 2026-03-01."

        Return ONLY a valid JSON object:
        {{
            "action": "action_name",
            "parameters": {{ "extracted_key": "extracted_value" }}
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
        try:
            json_match = re.search(r'\{.*\}', ai_response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                action = parsed.get("action", "chat")
            else:
                action = "chat"
                parsed = {}
        except:
            action = "chat"
            parsed = {}

        # --- REAL DATABASE ACTIONS (MUTATIONS) ---
        mutations = ["clock_in", "clock_out", "apply_leave", "post_announcement", "assign_task", "update_task_status"]
        
        if action in mutations:
            params = parsed.get("parameters", {})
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

                elif action == "post_announcement":
                    ann_data = {
                        "title": params.get("headline") or params.get("title") or "Announcement",
                        "message": params.get("content") or params.get("message") or "",
                        "event_for": params.get("target_audience") or "all",
                        "org_id": request.org_id,
                        "created_at": datetime.now().isoformat(),
                        "event_date": today,
                        "event_time": now_time,
                        "location": "Broadcast"
                    }
                    res = supabase.table("announcements").insert(ann_data).execute()
                    if res.data:
                        data_context = f"SUCCESS: Announcement '{ann_data['title']}' has been posted to {ann_data['event_for']}."
                    else:
                        data_context = "ERROR: Failed to post announcement."
                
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
                
                else:
                    data_context = f"ACTION_PREPARED: The action '{action}' is ready for integration."
                
            except Exception as e:
                logger.error(f"Error performing {action}: {e}")
                data_context = f"ERROR: Failed to perform {action} due to a system error."

        # --- DATA FETCHING (Enhanced for ALL Roles) ---
        elif action == "get_tasks" or "task" in query.lower():
            try:
                t_query = supabase.table("tasks").select("title, status, due_date, assigned_to_name")
                
                # MANAGER LOGIC: If asking for "tasks of", "team", "everyone", or specific person
                triggers = ["team", "everyone", "all", "project", "member", "tasks of", "task of", "assigned to", "status of", "who", "working on"]
                is_team_query = any(w in query.lower() for w in triggers)
                
                # If the user explicitly asks about someone else (simple heuristic: query length > 0 and doesn't contain "my")
                if "my " not in query.lower() and " i " not in query.lower() and "me" not in query.lower():
                     if any(name_part in query.lower() for name_part in ["tasks", "work"]):
                          is_team_query = True

                if not is_team_query:
                    # Default: Show only my tasks
                    t_query = t_query.eq("assigned_to", user_id)
                else:
                    # Contextually filter by project if available to avoid leaking other projects' data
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
        elif action == "get_team_members" or any(w in query.lower() for w in ["team members", "who is in my team", "people in my team", "team count"]):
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
        elif action == "get_attendance" or "attendance" in query.lower():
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
        elif action in ["get_pending_leaves", "get_leave_balance"] or any(w in query.lower() for w in ["leave", "allowance", "remains", "balance"]):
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
        
        response_prompt = f"""You are a professional workplace assistant.
        CURRENT USER: {request.user_id} (Role: {request.user_role})
        DETECTED ACTION: {action}
        
        IMPORTANT: 
        1. ALWAYS start your response by clearly stating the action you have detected and are performing (e.g. "I've detected that you want to assign a task...").
        2. The CONTEXT DATA contains the result of your action (SUCCESS/ERROR) or history records found in the database.
        3. Respond naturally and accurately based on the data provided. 
        4. If you see "SUCCESS", confirm to the user that the action was completed.
        5. IF AND ONLY IF THERE IS NO RELEVANT DATA AT ALL in the CONTEXT DATA for the specific question, respond EXACTLY with: "NO_DATA_FOUND_IN_DB" followed by a short explanation of what you looked for.
        6. If you see "USER_LEAVE_BALANCE_DATA", use it to answer balance/allowance questions. """
        if data_context:
            response_prompt += f"\n\nCONTEXT DATA:\n{data_context}\n\nUse this data to answer the user's question accurately."
        else:
            response_prompt += "\n\nCONTEXT DATA: No specific records found in database."

        friendly_response = together_client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            messages=[
                {"role": "system", "content": response_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        # [CRITICAL FIX] 
        # Always return action="chat" to ensure the frontend displays the text.
        action = "chat"
            
        final_response = friendly_response.choices[0].message.content
            
        return SLMQueryResponse(
            response=final_response,
            action=action,
            data=parsed.get("parameters", {})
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
1. "slm": Use for:
   - USER DATA: "my tasks", "my attendance", "my balance", "team attendance".
   - PERSONAL ACTIONS: "Clock me in", "Clock me out", "Apply for 2 days leave".
   - ADMINISTRATIVE ACTIONS: "Approve Alice's leave", "Assign task to Bob", "Post announcement", "Broadcast to team".
   - MANAGEMENT ACTIONS: "Create project X", "Update project status to Active", "Add user to project".
   - HIRING ACTIONS: "Show hiring overview", "Get active jobs", "Candidate shortlist".
   - DATABASE QUERIES: "Who is in my team?", "List my completed tasks", "Check team status".
   - CRITICAL: Anything involving "performing" an action, "posting", "creating", or fetching specific records.

2. "rag": Use for:
   - DOCUMENT CONTENT: "What does the SLM Test Doc say?", "Information from project document".
   - COMPANY POLICIES: "What is the leave policy?", "Holiday calendar", "Expense regulations".
   - KNOWLEDGE BASE: "How to apply for leave?", "Guide for timesheets".
   - If the query mentions a specific document by name, ALWAYS use RAG.

3. "llm": Use ONLY for general greetings ("hello", "how are you"), casual chat, or help drafting generic text.
"""

# Keywords that suggest RAG (Document & Policy Queries)
RAG_KEYWORDS = [
    "policy guide", "handbook", "procedure manual", "holiday rules", "expense policy", 
    "hr guide", "what is the policy", "regulations", "company guidelines", "sop",
    "standard operating procedure", "compliance", "code of conduct", "employee manual",
    "benefits guide", "onboarding guide", "training material", "project documentation",
    "technical specs", "requirements document", "what does the document say",
    "read the policy", "check the handbook", "according to the manual"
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
    "create announcement", "company announcement",
    
    # Projects
    "create project", "update project", "project status", "my projects", "project members",
    "add member", "remove member", "project deadline",
    
    # Hiring & Recruitment
    "hiring overview", "job openings", "candidates", "applicants", "interview schedule",
    "shortlist candidate", "recruitment status",
    
    # Performance & Reports
    "my performance", "team performance", "attendance report", "task report",
    "productivity", "kpi", "metrics"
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

        target_system = None
        
        # Priority 1: Action Overrides (SLM)
        if any(k in request.query.lower() for k in SLM_KEYWORDS):
            target_system = "slm"
            logger.info("⚡ FORCING ROUTING TO [slm] due to Action Keywords.")
            
        # Priority 2: Knowledge Overrides (RAG)
        elif any(k in request.query.lower() for k in RAG_KEYWORDS):
            target_system = "rag"
            logger.info("⚡ FORCING ROUTING TO [rag] due to Knowledge Keywords.")
            
        # 2. If no override, use LLM Router
        if not target_system:
            messages = [
                {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
                {"role": "user", "content": request.query}
            ]
            
            router_response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0,
                response_format={"type": "json_object"}
            )
            
            routing_decision = json.loads(router_response.choices[0].message.content)
            target_system = routing_decision.get("system", "llm").lower()
            
        logger.info(f"Orchestrator routed '{request.query}' to [{target_system}]")
        
        # 2. Route to the appropriate handler
        if target_system == "slm":
            # Call SLM with full context
            slm_context = user_context.copy()
            slm_req = SLMQueryRequest(
                query=request.query,
                user_id=request.user_id,
                project_id=request.project_id,
                org_id=request.org_id,
                user_role=user_context.get("role", "employee"), 
                context=slm_context
            )
            slm_resp = await slm_chat(slm_req)
            
            slm_text = slm_resp.response if hasattr(slm_resp, 'response') else str(slm_resp)
            
            # --- HYBRID FALLBACK ---
            # If SLM says "NO_DATA_FOUND_IN_DB" and the query might be document-related, try RAG
            if "NO_DATA_FOUND_IN_DB" in slm_text:
                logger.info("⚠️ SLM returned NO_DATA. Attempting RAG fallback...")
                if request.org_id:
                    rag_req = RAGQueryRequest(
                        question=request.query,
                        org_id=request.org_id,
                        project_id=request.project_id
                    )
                    rag_resp = await rag_query(rag_req)
                    
                    # If RAG found something meaningful (simple heuristic)
                    if rag_resp and "answer" in rag_resp and len(rag_resp["answer"]) > 50:
                         logger.info("✅ RAG fallback SUCCESSFUL.")
                         return {
                            "system": "rag-fallback",
                            "response": rag_resp.get("answer"),
                            "sources": rag_resp.get("sources"),
                            "action": "chat"
                         }
            
            result = {
                "system": "slm",
                "response": slm_text, 
                "action": "chat" 
            }
            
            logger.info(f"📤 SENDING RESPONSE TO FRONTEND: {result}")
            return result

        elif target_system == "rag":
            # Call RAG with auto-filled IDs
            if not request.org_id:
                 # Try one last ditch effort if we have user_id but fetch failed or returned nothing
                 return {"system": "rag", "response": f"I couldn't find your Organization ID. Please ensure your account is linked to an organization. (User: {user_context.get('name')})"}
                
            rag_req = RAGQueryRequest(
                question=request.query,
                org_id=request.org_id,
                project_id=request.project_id
            )
            rag_resp = await rag_query(rag_req)
            return {
                "system": "rag", 
                "response": rag_resp.get("answer"),
                "sources": rag_resp.get("sources")
            }
            
        else:
            # Call LLM with Personalization
            # format the prompt with user details
            personalized_prompt = LLM_SYSTEM_PROMPT.format(
                user_name=user_context.get("name", "User"),
                user_role=user_context.get("role", "employee"),
                project_name=user_context.get("project_name", "None")
            )
            
            # We need to manually invoke openai here to inject the personalized prompt, 
            # OR update llm_query to accept a system prompt override. 
            # Easier to just call openai directly here or update llm_query.
            # Let's update llm_query's messages construction inside its function? 
            # No, llm_query is separate. Let's make a manual call here for maximum control or pass context.
            
            messages = [
                {"role": "system", "content": personalized_prompt},
                {"role": "user", "content": request.query}
            ]
            
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )

            return {
                "system": "llm",
                "response": response.choices[0].message.content
            }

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
            r = requests.get(url, headers={"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"})
            if r.status_code == 200:
                all_docs = r.json()
                # Sort by title length descending to match longest (most specific) title first
                all_docs.sort(key=lambda x: len(x.get('title', '')), reverse=True)
                
                q_lower = request.question.lower()
                for d in all_docs:
                    title = d.get('title', '')
                    all_doc_map[d['id']] = title
                    if title and title.lower() in q_lower:
                        doc_filters["document_id"] = d['id']
                        logger.info(f"Detected document mention: '{title}'")
                        break # Found the most specific match
        except Exception as e:
            logger.error(f"Error fetching existing doc metadata: {e}")

        # 2. Strategy: Direct Fetch vs Vector Search
        target_doc_id = doc_filters.get("document_id")
        final_matches = []
        
        if target_doc_id:
            logger.info(f"Directly fetching chunks for Document: {target_doc_id}")
            # Fetch all chunks for this specific document
            url = f"{SUPABASE_URL}/rest/v1/document_chunks?document_id=eq.{target_doc_id}&select=content,document_id"
            r = requests.get(url, headers={"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"})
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

        # 5. Generate Response
        prompt = f"""You are a professional AI Analyst for TalentOps. 
Answer the user's question based strictly on the provided document excerpts.

IMPORTANT:
- If sources are provided, name the document you got the answer from.
- If you find section numbers (like 3.2, 5.1), report what they contain.
- Be concise and factual.

CONTEXT:
{context_text}

USER QUESTION:
{request.question}
"""

        response = together_client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            messages=[
                {"role": "system", "content": "You are a professional AI consultant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        
        return {
            "answer": response.choices[0].message.content,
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
