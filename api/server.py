# api/server.py

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langgraph.types import Command
import shutil
import uuid
import os

from agent.graph import build_graph
from agent.memory import create_chain_with_memory, clear_memory
from agent.retriever import (
    load_pdfs, split_documents,
    create_vector_db, load_db
)

# ── App setup ────────────────────────────────────────────
app = FastAPI(
    title="MCP RAG Agent API",
    description="AI agent with RAG, memory, MCP tools and human approval",
    version="1.0.0"
)

# ✅ CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ✅ Serve frontend static files
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# ── Global state ─────────────────────────────────────────
db                = None
agent             = None
pending_approvals = {}

# ── Request/Response models ──────────────────────────────
class ChatRequest(BaseModel):
    question:   str
    session_id: str

class ChatResponse(BaseModel):
    answer:           str
    tool_used:        str
    confidence:       int
    attempts:         int
    session_id:       str
    needs_approval:   bool = False
    approval_message: str  = ""

class ApprovalRequest(BaseModel):
    session_id: str
    approved:   bool

class ApprovalResponse(BaseModel):
    answer:     str
    tool_used:  str
    confidence: int
    attempts:   int
    session_id: str

# ── Startup ───────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global db, agent
    print("Starting MCP RAG Agent API...")

    if not os.path.exists("vector_db"):
        print("Building vector database...")
        docs   = load_pdfs()
        chunks = split_documents(docs)
        db     = create_vector_db(chunks)
    else:
        print("Loading existing vector database...")
        db = load_db()

    agent = build_graph()
    print("Agent ready!")

# ── Routes ───────────────────────────────────────────────

@app.get("/")
def serve_frontend():
    """Serve the chat UI."""
    return FileResponse("frontend/index.html")

@app.get("/health")
def health_check():
    return {
        "status":       "running",
        "db_loaded":    db is not None,
        "agent_ready":  agent is not None
    }

@app.post("/session/new")
def new_session():
    session_id = str(uuid.uuid4())[:8]
    return {"session_id": session_id}

@app.post("/session/clear")
def clear_session(session_id: str):
    clear_memory(session_id)
    return {"message": f"Memory cleared for session {session_id}"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not agent or not db:
        raise HTTPException(status_code=503, detail="Agent not ready yet")

    config = {"configurable": {"thread_id": request.session_id}}

    initial_state = {
        "question":   request.question,
        "answer":     None,
        "tool_used":  None,
        "confidence": None,
        "attempts":   0
    }

    result = agent.invoke(initial_state, config=config)

    # ✅ Agent paused for human approval
    if isinstance(result, dict) and "__interrupt__" in result:
        interrupt_msg = result["__interrupt__"][0].value
        pending_approvals[request.session_id] = True

        return ChatResponse(
            answer            = "",
            tool_used         = "",
            confidence        = 0,
            attempts          = 0,
            session_id        = request.session_id,
            needs_approval    = True,
            approval_message  = interrupt_msg
        )

    return ChatResponse(
        answer     = result.get("answer",     "No answer generated"),
        tool_used  = result.get("tool_used",  "unknown"),
        confidence = result.get("confidence", 0),
        attempts   = result.get("attempts",   0),
        session_id = request.session_id
    )

@app.post("/approve", response_model=ApprovalResponse)
async def approve(request: ApprovalRequest):
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not ready")

    if request.session_id not in pending_approvals:
        raise HTTPException(
            status_code=400,
            detail="No pending approval for this session"
        )

    config      = {"configurable": {"thread_id": request.session_id}}
    human_input = "yes" if request.approved else "no"

    result = agent.invoke(Command(resume=human_input), config=config)
    del pending_approvals[request.session_id]

    return ApprovalResponse(
        answer     = result.get("answer",     "No answer generated"),
        tool_used  = result.get("tool_used",  "unknown"),
        confidence = result.get("confidence", 0),
        attempts   = result.get("attempts",   0),
        session_id = request.session_id
    )


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    global db

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted")

    save_path = os.path.join("data", "pdfs", file.filename)
    os.makedirs("data/pdfs", exist_ok=True)

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    print(f"PDF uploaded: {file.filename}")

    # ✅ Process ONLY the new PDF, not all PDFs again
    from langchain_community.document_loaders import PyPDFLoader
    loader    = PyPDFLoader(save_path)
    new_docs  = loader.load()

    from agent.retriever import split_documents
    new_chunks = split_documents(new_docs)

    # ✅ Add directly to existing DB — no deletion, no rebuild, no file lock issue
    db.add_documents(new_chunks)

    return {
        "message":  f"PDF '{file.filename}' uploaded successfully",
        "filename": file.filename,
        "chunks":   len(new_chunks)
    }

@app.get("/pdfs")
def list_pdfs():
    pdf_folder = os.path.join("data", "pdfs")
    if not os.path.exists(pdf_folder):
        return {"pdfs": []}
    files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]
    return {"pdfs": files}