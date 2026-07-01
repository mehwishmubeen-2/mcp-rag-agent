# agent/planner.py

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

PLANNER_PROMPT = """You are an AI agent planner.
Given the user's question, decide which ONE tool to use.

Available tools:
- rag        : answer from uploaded PDF documents
- filesystem : read or write local files on this computer
- github     : search GitHub repositories and code
- browser    : search the web for recent or live information

Rules:
- If question is about a document, PDF, CV, or resume → rag
- If question mentions a file name or local path → filesystem
- If question asks about code, repos, or GitHub → github
- If question needs current/live/recent information → browser
- When in doubt → rag

Question: {question}

Respond with ONLY one word — one of: rag, filesystem, github, browser
"""

def plan(question: str) -> str:
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    response = llm.invoke(PLANNER_PROMPT.format(question=question))
    tool = response.content.strip().lower()

    # safety fallback — if model returns anything unexpected
    if tool not in ["rag", "filesystem", "github", "browser"]:
        print(f"  [Planner returned unexpected: '{tool}' — falling back to rag]")
        tool = "rag"

    print(f"  [Planner chose: {tool}]")
    return tool