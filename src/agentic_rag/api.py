"""FastAPI 服务：REST + SSE 流式接口，带 API Key 鉴权。"""
from __future__ import annotations

import asyncio

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .agent.graph import run
from .config import settings
from .llm import llm
from .retrieval.hybrid import retriever

app = FastAPI(title="Agentic RAG E-commerce", version="0.1.0")


class ChatRequest(BaseModel):
    query: str
    user_id: str = "default"


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """鉴权：校验请求头 X-API-Key，防止未授权调用（调 LLM 要花钱）。"""
    if not settings.api_key:          # 没配置 key，跳过鉴权（开发模式）
        return
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="无效的 API Key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
async def chat(req: ChatRequest, _: None = Depends(verify_api_key)) -> dict:
    """异步对话，返回 {answer, route, plan, trace_id}。"""
    return await asyncio.to_thread(run, req.query, req.user_id)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, _: None = Depends(verify_api_key)):
    """真流式：RAG 检索上下文后，把 LLM 生成的每个 token 实时推送。"""

    async def gen():
        results = await asyncio.to_thread(retriever.search, req.query, 3)
        context = "\n".join(r.chunk.text for r in results)
        messages = [
            {"role": "system", "content": "你是电商智能客服，基于以下知识库内容回答并引用出处：\n" + context},
            {"role": "user", "content": req.query},
        ]
        async for token in llm.astream(messages):
            yield {"event": "token", "data": token}
        yield {"event": "done", "data": ""}

    return EventSourceResponse(gen())
