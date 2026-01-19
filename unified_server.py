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
            
            resp.raise_for_status()
            return type('Response', (), {'data': resp.json()})()
        except Exception as e:
            logger.error(f"Supabase Error: {e}")
            return type('Response', (), {'data': []})()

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
        user_role = request.user_role or "consultant"
        
        # Call Together AI for intent parsing
        system_prompt = """You are a workplace assistant. Parse the user's request and return a JSON object with:
        - action: The action to perform (e.g., "clock_in", "apply_leave", "get_tasks", "create_task", "greeting", "chat", "get_attendance")
        - parameters: Any relevant parameters extracted from the query
        
        Return ONLY valid JSON, no explanation."""
        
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

        # --- DATA FETCHING (Enhanced) ---
        data_context = ""
        
        # 1. TASKS
        if action == "get_tasks" or "task" in query.lower():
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
                
                recs = a_query.order("date", desc=True).limit(5).execute().data
                
                if recs:
                    att_list = "\n".join([f"- {r.get('date')}: In {r.get('clock_in')} - Out {r.get('clock_out')}" for r in recs])
                    data_context = f"Here are the attendance records:\n{att_list}"
                else:
                    data_context = "No attendance records found."
            except Exception as e:
                data_context = f"Error fetching attendance: {e}"

        # 3. LEAVES (New)
        elif action == "get_pending_leaves" or "leave" in query.lower():
            try:
                l_query = supabase.table("leaves").select("from_date, to_date, reason, status, employee_id") # Join with profile to get name if possible, or just ID
                
                if "team" not in query.lower() and "everyone" not in query.lower():
                    l_query = l_query.eq("employee_id", user_id)
                
                leaves = l_query.order("from_date", desc=True).limit(10).execute().data
                
                if leaves:
                    l_list = "\n".join([f"- {l.get('reason')} ({l.get('from_date')} to {l.get('to_date')}) - Status: {l.get('status')}" for l in leaves])
                    data_context = f"Here are the leave records:\n{l_list}"
                else:
                     data_context = "No leave records found."
            except Exception as e:
                data_context = f"Error fetching leaves: {e}"
        
        # Generate a friendly response WITH DATA
        response_prompt = """You are a helpful workplace assistant. 
        IMPORTANT: The CONTEXT DATA contains tasks for the ENTIRE PROJECT.
        1. If the user asks for "my tasks", filter ONLY tasks Assigned to the user (User ID or Name).
        2. If the user asks for "Tasks of [Name]", filter ONLY tasks Assigned to [Name].
        3. If the user asks for "Pending", DO NOT show tasks with Status: completed.
        4. Respond naturally and accurately based STRICTLY on the filtered data."""
        if data_context:
            response_prompt += f"\n\nCONTEXT DATA:\n{data_context}\n\nUse this data to answer the user's question accurately."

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

# System prompt for Orchestrator
ORCHESTRATOR_SYSTEM_PROMPT = """You are an intelligent router for the TalentOps ecosystem.
Your job is to analyze the user's query and route it to the correct backend system.

Available Systems:
1. "slm" (Small Language Model / Database): Use this for SPECIFIC DATA queries about the user, their tasks, attendance, leaves, projects, or team members.
   - Examples: "Show my tasks", "Am I late?", "Who is in my team?", "My leave balance", "Assign task to Alice".
2. "rag" (Retrieval Augmented Generation): Use this for GENERAL POLICY, documentation, handbooks, or "how-to" questions.
   - Examples: "What is the leave policy?", "How to submit expenses?", "Read the vacation rules".
3. "llm" (Large Language Model): Use this for GENERAL CONVERSATION, drafting emails, creative writing, or complex reasoning that doesn't need specific database or document access.
   - Examples: "Write a polite email", "Summarize this text", "What is the capital of France?"

Output strictly a JSON object: {"system": "slm" | "rag" | "llm", "reason": "short explanation"}"""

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
        # 0. Fetch User Context (Personalization)
        user_context = {}
        if request.user_id:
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
        
        # [FORCE OVERRIDE] Document queries should always go to RAG
        rag_keywords = ["doc", "document", "policy", "handbook", "guide", "manual", "rule", "pdf"]
        if any(k in request.query.lower() for k in rag_keywords):
            target_system = "rag"
            logger.info("⚡ FORCING ROUTING TO [rag] due to keywords.")
            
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
                user_role=user_context.get("role", "employee"), # Pass role!
                context=slm_context
            )
            slm_resp = await slm_chat(slm_req)
            
            result = {
                "system": "slm",
                "response": slm_resp.response if hasattr(slm_resp, 'response') else str(slm_resp), 
                "action": "chat" # FORCE CHAT ACTION GLOBALLY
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
        
        full_text = request.text or ""
        
        if len(full_text.strip()) < 5:
            return {"success": False, "message": "Text content too short"}
        
        # Chunk and embed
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
        # 1. Get embedding for the question
        q_emb = get_embeddings([request.question])
        if not q_emb:
            return {"answer": "Failed to process question", "sources": []}
        
        query_vector = q_emb[0]
        
        # 2. Search in Supabase (Vector Search)
        params = {
            "query_embedding": query_vector,
            "match_threshold": 0.5, # Adjust as needed
            "match_count": 5,
            "filter": {"org_id": request.org_id} # Removed strict project_id filter to allow org-wide docs
        }
        
        rpc_resp = supabase.rpc("match_documents", params).execute()
        
        context_text = ""
        sources = []
        
        if rpc_resp.data:
            for item in rpc_resp.data:
                context_text += f"---\n{item['content']}\n"
                # If we had document titles, we would add them here. 
                # For now just using ID or part of content
                sources.append(item['id'])
        
        if not context_text:
             context_text = "No relevant documents found in the database."

        # 3. Generate answer using Together AI (Llama 3)
        prompt = f"""You are a helpful assistant. Answer the user's question based ONLY on the following context.
If the context doesn't contain the answer, say "I couldn't find that information in the documents."

CONTEXT:
{context_text}

USER QUESTION:
{request.question}
"""

        response = together_client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        
        return {
            "answer": response.choices[0].message.content,
            "sources": sources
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
