"""LLM 与 Embedding 的薄封装，统一走 OpenAI 兼容协议。

同步 + 异步两套方法并存：
  - generate / generate_json       同步
  - agenerate / agenerate_json     异步（await）

异步的优势：调用 LLM/Embedding 都是 IO 等待，await 期间事件循环可以去处理
其它请求，从而提升并发能力。
"""
from __future__ import annotations

import json
from typing import Any

from openai import AsyncOpenAI, OpenAI

from .config import settings


class ChatModel:
    """OpenAI 兼容的 chat 封装，支持工具调用与 JSON 模式。"""

    def __init__(self, model: str | None = None, temperature: float | None = None) -> None:
        self.client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        self.async_client = AsyncOpenAI(
            base_url=settings.llm_base_url, api_key=settings.llm_api_key
        )
        self.model = model or settings.llm_model
        self.temperature = settings.temperature if temperature is None else temperature

    def _parse(self, resp: Any) -> dict[str, Any]:
        """把响应解析成统一的 content / tool_calls / usage 结构（同步异步共用）。"""
        msg = resp.choices[0].message
        out: dict[str, Any] = {"content": msg.content or "", "tool_calls": None, "usage": None}
        if msg.tool_calls:
            out["tool_calls"] = [
                {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                for tc in msg.tool_calls
            ]
        if resp.usage:
            out["usage"] = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
        return out

    def _build_kwargs(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, temperature: float | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = tools
        return kwargs

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """同步调用 chat。"""
        resp = self.client.chat.completions.create(**self._build_kwargs(messages, tools, temperature))
        return self._parse(resp)

    async def agenerate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """异步调用 chat。"""
        resp = await self.async_client.chat.completions.create(
            **self._build_kwargs(messages, tools, temperature)
        )
        return self._parse(resp)

    def generate_json(self, messages: list[dict[str, Any]], temperature: float | None = None) -> Any:
        """同步，要求模型返回 JSON 对象。"""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content or "{}")

    async def agenerate_json(self, messages: list[dict[str, Any]], temperature: float | None = None) -> Any:
        """异步，要求模型返回 JSON 对象。"""
        resp = await self.async_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content or "{}")

    def stream(self, messages: list[dict[str, Any]], temperature: float | None = None):
        """同步流式：yield 每个 token（一个字一个字返回）。"""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            stream=True,   # 关键：开启流式
        )
        for chunk in resp:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    async def astream(self, messages: list[dict[str, Any]], temperature: float | None = None):
        """异步流式：yield 每个 token。"""
        resp = await self.async_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            stream=True,
        )
        async for chunk in resp:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content


class EmbeddingModel:
    """OpenAI 兼容的 embedding 封装。"""

    def __init__(self, model: str | None = None) -> None:
        self.client = OpenAI(
            base_url=settings.embedding_base_url, api_key=settings.embedding_api_key
        )
        self.async_client = AsyncOpenAI(
            base_url=settings.embedding_base_url, api_key=settings.embedding_api_key
        )
        self.model = model or settings.embedding_model

    def _sort(self, resp: Any) -> list[list[float]]:
        # 按输入顺序排序（不同服务商返回顺序可能不一致）
        data = sorted(resp.data, key=lambda d: d.index)
        return [d.embedding for d in data]

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return self._sort(resp)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        resp = await self.async_client.embeddings.create(model=self.model, input=texts)
        return self._sort(resp)

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    async def aembed_query(self, text: str) -> list[float]:
        return (await self.aembed([text]))[0]


llm = ChatModel()
embedder = EmbeddingModel()
