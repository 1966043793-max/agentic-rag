"""FastAPI 服务：REST + SSE 流式接口。"""
from __future__ import annotations

import asyncio

from fastapi import FastAPI
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .agent.graph import run

app = FastAPI(title="Agentic RAG E-commerce", version="0.1.0")


class ChatRequest(BaseModel):
    query: str
    user_id: str = "default"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
async def chat(req: ChatRequest) -> dict:
    """异步对话，返回 {answer, route, plan, trace_id}。

    asyncio.to_thread 把同步的 Agent 流程丢进线程池执行，
    事件循环在等待时可以去处理其它请求，不会被阻塞。
    """
    return await asyncio.to_thread(run, req.query, req.user_id)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE 流式：依次下发 route / answer / trace 事件。"""

    def gen():
        result = run(req.query, req.user_id)
        yield {"event": "route", "data": result["route"]}
        yield {"event": "answer", "data": result["answer"]}
        yield {"event": "trace", "data": result["trace_id"]}

    return EventSourceResponse(gen())
