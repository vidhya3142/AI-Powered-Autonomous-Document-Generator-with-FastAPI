# Autonomous Agent – Python AI Engineer Assignment

## Architecture

```
POST /agent  or  POST /agent/info  (FastAPI)
       │
       ▼
  AgentRequest — input validation (10–2000 chars)
       │
       ▼
  LangGraph Agent (agent.py)
  ┌──────────────────────────────────────────────┐
  │  todo_node      — break request into tasks   │
  │       │                                      │
  │  executor_node  — Tavily search + LLM write  │
  │       │                                      │
  │  validator_node — LLM critique (strict)      │
  │       │                                      │
  │   PASSED? ──no──► executor_node  (retry)     │
  │       │           (max 5 retries)            │
  │      yes                                     │
  │       ▼                                      │
  │  docwriter_node — markdown → .docx           │
  └──────────────────────────────────────────────┘
       │
       ▼
  POST /agent      → .docx download + metadata headers
  POST /agent/info → JSON (summary + todo_list + base64 doc)
```

## Engineering Improvement: Multi-step Planning + Reflection/Self-check

**What:** The agent follows a 4-node pipeline with a built-in retry loop:
1. `todo_node` — explicit task decomposition before any writing starts
2. `executor_node` — Tavily web search + LLM document writing
3. `validator_node` — independent LLM critique (separate instance, higher temperature)
4. `docwriter_node` — structured Word document generation

**Why:** Without explicit planning, LLMs jump straight to output and skip important steps. Forcing a task plan first improves reasoning quality and makes the agent's decision process transparent. The validator runs as a separate LLM instance at `temperature=0.7` (vs executor at `0.3`) so it doesn't rubber-stamp its own output.

**How the reflection works:** `validator_node` acts as a senior editor — it scores the document on structure, depth, evidence, relevance, and tone. If it replies `FAILED`, the specific issues are passed back to `executor_node` which rewrites the document addressing that feedback. This loop runs up to 5 times before accepting the best available draft.

## Technologies

| Component | Technology |
|-----------|-----------|
| Agent framework | LangGraph |
| LLM | Groq — LLaMA 3.3 70B (free tier) |
| Web search | Tavily API |
| API | FastAPI |
| Document generation | python-docx |

## Setup

```bash
pip install -r requirements.txt
```

Add both API keys to `.env`:
```
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
```

- Groq free tier: https://console.groq.com
- Tavily free tier: https://app.tavily.com

## Run

```bash
python -m uvicorn main:app --reload
```

## Test

```bash
python test_agent.py
```

Or with curl (direct download):
```bash
curl -X POST http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"request": "Create a project proposal for a customer loyalty program."}' \
  --output proposal.docx -D -
```

## API

### POST /agent
Returns the `.docx` file as a direct download. Metadata is in the response headers.

**Request:**
```json
{ "request": "Your natural language request here" }
```

**Response:** binary `.docx` file with headers:
```
Content-Disposition: attachment; filename="Document_Title.docx"
X-Status: success
X-Document-Title: Document Title
X-Summary: Generated 'Document Title' with 6 tasks completed.
X-Todo-List: Task 1 | Task 2 | Task 3 | ...
```

---

### POST /agent/info
Returns JSON with the full summary, task list, and base64-encoded document.

**Request:**
```json
{ "request": "Your natural language request here" }
```

**Response:**
```json
{
  "status": "success",
  "document_title": "...",
  "summary": "Generated '...' with 6 tasks completed.",
  "todo_list": ["Research the topic", "Write executive summary", "..."],
  "document_base64": "<base64 encoded .docx>"
}
```

**Decode the document:**
```python
import base64, requests

resp = requests.post("http://localhost:8000/agent/info", json={"request": "..."})
data = resp.json()
with open("output.docx", "wb") as f:
    f.write(base64.b64decode(data["document_base64"]))
```

## Tradeoff: Autonomous Planning vs Deterministic Workflows

The agent uses autonomous planning — the LLM decides how to break down the task — rather than a hardcoded step sequence. This makes it flexible across diverse request types but less predictable. The tradeoff is managed by the `todo_node` enforcing upfront decomposition and the `validator_node` retry loop catching poor outputs before they reach the document stage.
