# agent/graph.py

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt          # ✅ import interrupt
from langgraph.checkpoint.memory import MemorySaver  # ✅ import checkpointer
from typing import TypedDict, Optional
from dotenv import load_dotenv

load_dotenv()

# ── State ────────────────────────────────────────────────
class AgentState(TypedDict):
    question:   str
    answer:     Optional[str]
    tool_used:  Optional[str]
    confidence: Optional[int]
    attempts:   int

# ── Helper — detect sensitive actions ───────────────────
def is_sensitive_action(question: str) -> tuple:
    """
    Returns (is_sensitive, action, filename)
    Examples:
      "delete report.pdf"  → (True,  "delete", "report.pdf")
      "write notes.txt"    → (True,  "write",  "notes.txt")
      "list files"         → (False, "",        "")
    """
    q         = question.lower()
    words     = question.split()

    # find filename (any word containing a dot)
    filename  = next((w for w in words if "." in w and "/" not in w), "the file")

    if any(word in q for word in ["delete", "remove", "erase"]):
        return (True, "delete", filename)

    if any(word in q for word in ["write", "create", "overwrite", "save"]):
        return (True, "write", filename)

    return (False, "", "")

# ── Nodes ────────────────────────────────────────────────

def planner_node(state: AgentState) -> AgentState:
    from agent.planner import plan
    tool = plan(state["question"])
    return {**state, "tool_used": tool}

def rag_node(state: AgentState) -> AgentState:
    from agent.retriever import load_db, ask_question
    print("  [RAG node running...]")
    db     = load_db()
    answer = ask_question(state["question"], db)
    return {**state, "answer": answer}

def filesystem_node(state: AgentState) -> AgentState:
    from mcp.filesystem_server import FilesystemServer
    print("  [Filesystem node running...]")
    fs       = FilesystemServer()
    question = state["question"]
    q_lower  = question.lower()

    # ✅ Check if this is a sensitive action BEFORE doing anything
    sensitive, action, filename = is_sensitive_action(question)

    if sensitive:
        # ✅ PAUSE here — ask human for approval
        # interrupt() stops the graph and sends this message to main.py
        approval = interrupt(
            f"⚠️  Sensitive action detected!\n"
            f"   Action  : {action.upper()}\n"
            f"   File    : {filename}\n"
            f"   Approve? (yes/no)"
        )

        # graph resumes here after human responds
        if approval.lower().strip() not in ["yes", "y"]:
            return {**state, "answer": f"Action cancelled. '{action} {filename}' was not approved."}

        # ✅ Human approved — now execute the action
        if action == "delete":
            answer = fs.delete_file(filename)
        elif action == "write":
            answer = fs.write_file(filename, "")
            answer = f"File created: {filename}"
        else:
            answer = "Action executed."

        return {**state, "answer": answer}

    # ── Non-sensitive filesystem actions (no approval needed) ──
    if any(word in q_lower for word in
           ["list", "show", "what files", "all files",
            "subfolders", "structure", "tree", "folder"]):

        recursive = any(word in q_lower for word in
                        ["all", "sub", "tree", "structure",
                         "recursive", "inside", "folder"])

        items  = fs.list_directory(".", recursive=recursive)
        header = "Project structure:" if recursive else "Files in project:"
        answer = header + "\n" + "\n".join(items)

    elif any(word in q_lower for word in ["read", "open"]):
        words    = question.split()
        filename = next((w for w in words if "." in w), None)
        answer   = fs.read_file(filename) if filename else \
                   "Please mention the specific filename you want to read."
    else:
        answer = ("I can help with files. Try asking:\n"
                  "- 'List all files in my project'\n"
                  "- 'Show project structure'\n"
                  "- 'Read main.py'\n"
                  "- 'Delete notes.txt'\n"
                  "- 'Write to output.txt'")

    return {**state, "answer": answer}

def github_node(state: AgentState) -> AgentState:
    from mcp.github_server import GithubServer
    from langchain_groq import ChatGroq
    print("  [GitHub node running...]")

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    clean_query = llm.invoke(
        f"Extract only the search keywords from this question for a GitHub search. "
        f"Return maximum 4 words, no punctuation:\n{state['question']}"
    ).content.strip()
    print(f"  [GitHub query: {clean_query}]")

    gh    = GithubServer()
    repos = gh.search_repos(clean_query, max_results=5)

    if repos:
        lines = []
        for r in repos:
            desc = (r.get("description") or "No description")[:150]
            lines.append(
                f"• {r['name']} ⭐{r['stars']}\n"
                f"  {desc}\n"
                f"  {r['url']}"
            )
        answer = "GitHub repositories found:\n\n" + "\n\n".join(lines)
    else:
        answer = f"No repositories found for '{clean_query}'."

    return {**state, "answer": answer[:3000]}

def browser_node(state: AgentState) -> AgentState:
    from mcp.browser_server import BrowserServer
    print("  [Browser node running...]")
    br     = BrowserServer()
    result = br.search_web(state["question"])
    answer = f"Web search results:\n\n{result[:2000]}"
    return {**state, "answer": answer}

def reflection_node(state: AgentState) -> AgentState:
    from agent.reflection import reflect
    result = reflect(state["question"], state["answer"])
    return {
        **state,
        "confidence": result["score"],
        "attempts":   state.get("attempts", 0) + 1
    }

# ── Routing ──────────────────────────────────────────────

def route_to_tool(state: AgentState) -> str:
    return state.get("tool_used", "rag")

def route_after_reflection(state: AgentState) -> str:
    confidence = state.get("confidence", 100)
    attempts   = state.get("attempts", 0)

    if confidence >= 70:
        return "done"
    elif attempts >= 2:
        print("  [Max attempts reached — returning best answer]")
        return "done"
    else:
        print(f"  [Confidence {confidence}% too low — retrying...]")
        return "retry"

# ── Build graph ──────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)

    g.add_node("planner",    planner_node)
    g.add_node("rag",        rag_node)
    g.add_node("filesystem", filesystem_node)
    g.add_node("github",     github_node)
    g.add_node("browser",    browser_node)
    g.add_node("reflection", reflection_node)

    g.set_entry_point("planner")

    g.add_conditional_edges("planner", route_to_tool, {
        "rag":        "rag",
        "filesystem": "filesystem",
        "github":     "github",
        "browser":    "browser"
    })

    g.add_edge("rag",        "reflection")
    g.add_edge("filesystem", "reflection")
    g.add_edge("github",     "reflection")
    g.add_edge("browser",    "reflection")

    g.add_conditional_edges("reflection", route_after_reflection, {
        "retry": "planner",
        "done":  END
    })

    # ✅ MemorySaver required for interrupt() to work
    checkpointer = MemorySaver()
    return g.compile(checkpointer=checkpointer)