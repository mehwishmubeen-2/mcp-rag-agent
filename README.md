#  MCP RAG Agent

A full-stack AI agent that combines **Retrieval-Augmented Generation (RAG)**, **conversational memory**, **multi-tool orchestration via MCP**, and **human-in-the-loop approval** — built from scratch with LangChain, LangGraph, and FastAPI.

The agent can answer questions from uploaded PDFs, search GitHub repositories, browse the web, and read local files — automatically choosing the right tool for each question.

---

##  Features

-  **RAG Pipeline** — Upload PDFs and ask questions answered directly from their content
-  **Conversational Memory** — Remembers context across a conversation, isolated per user session
-  **MCP Tool Servers** — Filesystem access, GitHub repository search, and live web search
-  **Agentic Planning** — LangGraph-powered planner automatically picks the right tool for each question
-  **Self-Reflection** — Agent evaluates its own answers and retries if confidence is low
-  **Human-in-the-Loop Approval** — Pauses and asks for confirmation before sensitive actions (e.g. deleting files)
-  **REST API** — FastAPI backend with full Swagger documentation
-  **Chat UI** — Clean, responsive web interface with PDF upload and live tool/confidence indicators

---

## Architecture
Every tool call passes through a **reflection node**, which scores the answer's confidence and retries with a different approach if it falls below threshold.

User
│
▼
┌─────────────────┐
│   FastAPI        │
│   Backend         │
└─────────────────┘
│
▼
┌─────────────────┐
│  LangGraph Agent │
└─────────────────┘
│
┌──────┼──────┬──────────┐
▼      ▼      ▼          ▼
RAG  Filesystem GitHub  Browser
│      │      │          │
▼      ▼      ▼          ▼
Chroma  Local   GitHub    DuckDuckGo
Vector  Files    API     + Wikipedia
DB

##  Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq API (`llama-3.1-8b-instant`) |
| Orchestration | LangGraph (`StateGraph`) |
| Embeddings | HuggingFace (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB |
| Memory | LangChain (`ConversationBufferMemory`, session-isolated) |
| Backend | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS |
| Tools | PyPDF, PyGithub, DuckDuckGo Search (`ddgs`), Wikipedia API |

##  Project Structure
mcp-rag-agent/
├── api/
│   └── server.py          # FastAPI routes
├── agent/
│   ├── retriever.py        # RAG pipeline (load, chunk, embed, retrieve)
│   ├── memory.py            # Session-based conversational memory
│   ├── planner.py           # Decides which tool to use
│   ├── reflection.py        # Scores answer confidence
│   └── graph.py             # LangGraph StateGraph definition
├── mcp/
│   ├── filesystem_server.py # Read/write/list/delete local files
│   ├── github_server.py     # GitHub repo search (English-filtered)
│   └── browser_server.py    # Web search + Wikipedia fallback
├── frontend/
│   └── index.html           # Chat UI
├── data/pdfs/                # Uploaded PDF storage
└── vector_db/                 # Persisted Chroma vector store


---

##  Getting Started

### 1. Clone and set up environment

````bash
git clone https://github.com/<your-username>/mcp-rag-agent.git
cd mcp-rag-agent

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
````

### 2. Install dependencies

````bash
pip install -r requirements.txt
````

### 3. Configure environment variables

Create a `.env` file in the root directory:

````env
GROQ_API_KEY=your_groq_api_key_here
GITHUB_TOKEN=your_github_token_here   # optional, increases rate limits
````

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 4. Add a PDF

Place a PDF inside `data/pdfs/`, or upload one later through the UI.

### 5. Run the application

````bash
python main.py
````

Then open:

````
http://127.0.0.1:8000
````

---

## 🔌 API Endpoints

| Method | Endpoint         | Description                       |
| ------ | ---------------- | ---------------------------------- |
| GET    | `/health`        | Check server status                |
| POST   | `/session/new`   | Create a new conversation session  |
| POST   | `/session/clear` | Clear memory for a session         |
| POST   | `/chat`          | Send a question, get an answer     |
| POST   | `/approve`       | Approve/reject a pending action    |
| POST   | `/upload-pdf`    | Upload a new PDF to the knowledge base |
| GET    | `/pdfs`          | List all uploaded PDFs             |
| GET    | `/docs`          | Interactive Swagger documentation  |

---



##  License

MIT License — free to use, modify, and learn from.

---

##  Author

Built by **Mehwish Mubeen** — Final-year Computer Science student, Full Stack Developer & AI/ML Engineer.

[GitHub](https://github.com/mehwishmubeen-2) · [Portfolio](https://portfolio-meh.netlify.app)
````
