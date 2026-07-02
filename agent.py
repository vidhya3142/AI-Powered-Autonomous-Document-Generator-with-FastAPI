import io
import json
import os
import re
import time
from datetime import datetime
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from tavily import TavilyClient
from docx import Document

load_dotenv()

# One LLM instance shared across all nodes — no need to reinitialise per call
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    api_key=os.getenv("GROQ_API_KEY"),
)

# Tavily client for web search — initialised once at startup
_tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# How many times the executor can rewrite before we accept whatever we have
MAX_RETRIES = 5


# Shared state passed between every node in the graph.
# LangGraph handles routing this dict automatically — each node returns
# only the keys it changed, and LangGraph merges them into the state.
class State(TypedDict):
    user_request:     str        # the original request from the user
    todo_list:        list[str]  # task breakdown produced by todo_node
    document_content: str        # markdown draft written by executor_node
    document_title:   str        # title pulled out by docwriter_node
    validation_ok:    bool       # whether the validator approved the draft
    validation_notes: str        # critic feedback passed back to executor on retry
    retry_count:      int        # tracks how many rewrites have happened
    docx_bytes:       bytes      # final Word file produced by docwriter_node


# --- Node 1: todo_node ---
# Breaks the user request into a numbered task list before any writing starts.
# Doing this first forces the agent to think about what the document needs
# rather than jumping straight into generating content.
def todo_node(state: State) -> dict:
    print("\n[1] TODO — planning tasks...")

    response = llm.invoke([
        SystemMessage(content=(
            "You are a planning agent. "
            "Given a user request, produce a numbered TODO list of steps needed "
            "to research and write a professional business document. "
            "Output ONLY a numbered list, one step per line, no extra text. "
            "Example:\n1. Research the topic\n2. Write executive summary\n..."
        )),
        HumanMessage(content=state["user_request"]),
    ])

    # Pull out lines that start with a number and strip the "1." prefix
    lines = response.content.strip().splitlines()
    todo_list = [
        re.sub(r"^\d+\.\s*", "", line).strip()
        for line in lines
        if re.match(r"^\d+\.", line.strip())
    ]

    print(f"   {len(todo_list)} tasks planned")
    for i, task in enumerate(todo_list, 1):
        print(f"   {i}. {task}")

    return {"todo_list": todo_list}


# --- Node 2: executor_node ---
# Does the actual research + writing. On a retry it receives the validator's
# feedback via validation_notes and is expected to fix the specific issues.
def executor_node(state: State) -> dict:
    print("\n[2] EXECUTOR — researching and writing...")

    # Pull live web results to ground the document in real information
    print(f"   Searching: '{state['user_request'][:60]}'")
    search_response = _tavily.search(query=state["user_request"], max_results=5)
    snippets = [r["content"] for r in search_response.get("results", []) if r.get("content")]
    research = "\n\n".join(snippets) if snippets else "No search results found."
    print(f"   Got {len(snippets)} results ({len(research)} chars)")

    today = datetime.now().strftime("%B %d, %Y")
    todo_text = "\n".join(f"{i+1}. {t}" for i, t in enumerate(state["todo_list"]))

    # If this is a retry, append the critic's notes so the LLM knows what to fix
    retry_note = ""
    if state.get("validation_notes"):
        retry_note = (
            f"\n\nPREVIOUS DRAFT WAS REJECTED. Fix these issues:\n{state['validation_notes']}"
        )

    response = llm.invoke([
        SystemMessage(content=(
            "You are a professional research writer. "
            "You receive a user request, a task plan, and raw research data. "
            "Your job is to turn these into a single, well-structured Markdown document a reader can act on.\n\n"
            "How to write it:\n"
            "- Open with a concise overview that frames what the document covers and why it matters.\n"
            "- Dedicate a ## section to each major aspect of the request — do not merge unrelated ideas into one section.\n"
            "- Pull specific facts, figures, and examples directly from the research data. "
            "If the request involves numbers (goals, counts, rankings, dates, records), present them in a Markdown table.\n"
            "- Use bullet points for lists of items; use prose for explanations and context.\n"
            "- Every claim should come from the research. Do not pad with generic statements.\n\n"
            "Format rules: ## headings, - bullets, **bold** for key terms. "
            "Minimum 4 sections, minimum 600 words. Output the Markdown only — no preamble, no sign-off."
        )),
        HumanMessage(content=(
            f"Date: {today}\n\n"
            f"Request: {state['user_request']}\n\n"
            f"TODO list:\n{todo_text}\n\n"
            f"Research:\n{research}"
            f"{retry_note}"
        )),
    ])

    content = response.content.strip()
    print(f"   Draft written ({len(content)} chars)")

    # brief pause so the validator call doesn't immediately hit the same
    # rate limit window as the executor — Groq free tier is ~6k tokens/min
    time.sleep(5)

    return {"document_content": content}


# Separate LLM instance for the validator at higher temperature so it's
# more critical and less likely to rubber-stamp the executor's output.
_validator_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    api_key=os.getenv("GROQ_API_KEY"),
)


# --- Node 3: validator_node ---
# Uses a separate LLM instance at higher temperature so it's less agreeable
# than the executor. The prompt forces it to check specific criteria and
# return structured feedback the executor can act on.
def validator_node(state: State) -> dict:
    print("\n[3] VALIDATOR — reviewing draft...")

    response = _validator_llm.invoke([
        SystemMessage(content=(
            "You are a senior editor at a consulting firm. A junior analyst has submitted a document "
            "for client delivery. Your job is to decide if it is ready to send — you will be held "
            "accountable if a substandard document reaches the client, so you reject anything doubtful.\n\n"
            "Before deciding, silently score the document on these dimensions:\n"
            "- Structure: does it have 4+ titled sections covering distinct aspects of the topic?\n"
            "- Depth: is it 600+ words with specific facts, figures, or recommendations — not padding?\n"
            "- Evidence: does it use the research data rather than generic statements? "
            "If the request asks for counts, goals, stats, or records — are exact numbers present? "
            "Vague phrases like 'numerous goals' or 'many titles' in place of actual figures is an automatic fail.\n"
            "- Relevance: does every section tie back to the exact request, nothing off-topic?\n"
            "- Tone: professional throughout, zero filler closings or transitional clichés?\n\n"
            "If any dimension is weak, the document is not ready. Reply FAILED with a concise bullet list "
            "of what specifically needs to change — be precise enough that a rewrite can fix it.\n"
            "Only reply PASSED if you would genuinely send this to a client without edits."
        )),
        HumanMessage(content=(
            f"Original request: {state['user_request']}\n\n"
            f"Document:\n{state['document_content']}"
        )),
    ])

    verdict = response.content.strip()
    print(f"   Verdict: {verdict[:120]}")

    if verdict.upper().startswith("PASSED"):
        return {"validation_ok": True, "validation_notes": verdict}
    else:
        return {
            "validation_ok": False,
            "validation_notes": verdict,
            "retry_count": state["retry_count"] + 1,
        }


# --- Node 4: docwriter_node ---
# Converts the markdown draft into a structured Word document.
# We ask the LLM to reformat the content as JSON first — this avoids
# writing a markdown parser and keeps the docx output clean and consistent.
def docwriter_node(state: State) -> dict:
    print("\n[4] DOCWRITER — building Word file...")

    response = llm.invoke([
        SystemMessage(content=(
            'Convert the document to JSON: {"title": "...", "sections": [{"heading": "...", "body": "..."}]}\n'
            "Plain text only in body — no markdown symbols."
        )),
        HumanMessage(content=state["document_content"]),
    ])

    raw = response.content.strip()

    # LLMs sometimes wrap JSON in ```code fences``` — strip them if present
    if "```" in raw:
        raw = raw.split("```")[1].lstrip("json").strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # If the JSON is malformed, fall back to a single-section document
        # rather than crashing — better to return something than nothing
        data = {
            "title": state["user_request"][:60],
            "sections": [{"heading": "Document", "body": state["document_content"]}],
        }

    doc = Document()
    doc.add_heading(data.get("title", "Document"), level=0)
    for section in data.get("sections", []):
        doc.add_heading(section.get("heading", ""), level=1)
        doc.add_paragraph(section.get("body", ""))

    # Save to an in-memory buffer — no temp files needed
    buf = io.BytesIO()
    doc.save(buf)
    docx_bytes = buf.getvalue()

    print(f"   Done ({len(docx_bytes):,} bytes)")
    return {"docx_bytes": docx_bytes, "document_title": data.get("title", "Document")}


# Routing function called after validator_node.
# Returns the name of the next node for LangGraph to jump to.
def after_validation(state: State) -> str:
    if state["validation_ok"]:
        return "docwriter"
    if state["retry_count"] >= MAX_RETRIES:
        # Avoid an infinite loop — accept the best draft we have
        print(f"   Reached max retries ({MAX_RETRIES}), moving on")
        return "docwriter"
    return "executor"  # send back for a rewrite with the critic's notes


def build_graph():
    g = StateGraph(State)

    g.add_node("todo",      todo_node)
    g.add_node("executor",  executor_node)
    g.add_node("validator", validator_node)
    g.add_node("docwriter", docwriter_node)

    g.add_edge(START,      "todo")
    g.add_edge("todo",     "executor")
    g.add_edge("executor", "validator")

    # validator either loops back to executor or proceeds to docwriter
    g.add_conditional_edges(
        "validator",
        after_validation,
        {"docwriter": "docwriter", "executor": "executor"},
    )

    g.add_edge("docwriter", END)
    return g.compile()


# Build the graph once at import time — reused for every request
_graph = build_graph()


def run_agent(user_request: str) -> dict:
    print(f"\n{'='*55}\nREQUEST: {user_request[:80]}\n{'='*55}")

    result = _graph.invoke({
        "user_request":     user_request,
        "todo_list":        [],
        "document_content": "",
        "document_title":   "",
        "validation_ok":    False,
        "validation_notes": "",
        "retry_count":      0,
        "docx_bytes":       b"",
    })

    return {
        "todo_list":        result["todo_list"],
        "document_title":   result["document_title"],
        "document_content": result["document_content"],
        "docx_bytes":       result["docx_bytes"],
    }
