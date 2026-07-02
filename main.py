"""
main.py — FastAPI entry point.
Run: python -m uvicorn main:app --reload
"""
import base64
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, field_validator

from agent import run_agent

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

app = FastAPI(title="Autonomous Agent API", version="1.0.0")


class AgentRequest(BaseModel):
    request: str

    @field_validator("request")
    @classmethod
    def validate_request(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 10:
            raise ValueError("Request is too short — please be more descriptive.")
        if len(v) > 2000:
            raise ValueError("Request is too long — keep it under 2000 characters.")
        return v


@app.post("/agent")
async def agent_endpoint(body: AgentRequest):
    try:
        result = run_agent(body.request)

        # Use the document title as the filename, spaces swapped for underscores
        filename = result["document_title"].replace(" ", "_") + ".docx"
        summary  = f"Generated '{result['document_title']}' with {len(result['todo_list'])} tasks completed."

        # Return the .docx as a direct download.
        # Metadata (status, title, summary, task list) goes in response headers
        # so the caller gets everything in one request without a separate JSON call.
        return Response(
            content=result["docx_bytes"],
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Status":            "success",
                "X-Document-Title":    result["document_title"],
                "X-Summary":           summary,
                "X-Todo-List":         " | ".join(result["todo_list"]),
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/agent/info")
async def agent_info_endpoint(body: AgentRequest):
    try:
        result  = run_agent(body.request)
        summary = f"Generated '{result['document_title']}' with {len(result['todo_list'])} tasks completed."
        return {
            "status":          "success",
            "document_title":  result["document_title"],
            "summary":         summary,
            "todo_list":       result["todo_list"],
            "document_base64": base64.b64encode(result["docx_bytes"]).decode(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
async def health():
    return {"status": "ok"}
