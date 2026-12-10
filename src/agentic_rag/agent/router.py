"""查询路由：三层级联（规则 → 语义 → LLM 兜底）。

设计思想：用最便宜的方法先筛，筛不掉的才升级到更贵的方法。
  第 1 层 规则层：关键词正则，免费、毫秒级，识别明确的关键词
  第 2 层 语义层：embedding 相似度，便宜，识别「字面不同、语义相同」的问题
  第 3 层 LLM 兜底：最准但最贵，处理前面都识别不了的模糊问题
"""
from __future__ import annotations

import re

import numpy as np

from ..config import settings
from ..llm import embedder, llm

_VALID_ROUTES = {"rag", "data", "analytics", "chitchat"}

# ---- 语义层的意图锚点示例 ----
_INTENT_EXAMPLES = {
    "rag": ["退货政策", "无理由退货", "运费谁承担", "会员权益", "售后保修", "配送规则"],
    "data": ["查订单", "查商品", "客户信息", "退款记录", "价格库存"],
    "analytics": ["退款率排名", "销售额统计", "对比分析", "哪个商品卖得最好"],
    "chitchat": ["你好", "谢谢", "再见"],
}

# 语义层阈值：相似度超过它才认定，否则降级到 LLM
_SEMANTIC_THRESHOLD = 0.6

_ROUTE_SYSTEM = (
    "你是电商智能助手的路由器。把用户问题归入以下四类之一：\n"
    "- rag：询问政策、规则、流程、权益等文档内容（退货/售后/配送/会员等）\n"
    "- data：查询单个结构化数据（订单、商品、客户、退款）\n"
    "- analytics：需要多步分析或聚合统计（排名、趋势、对比、归因、占比）\n"
    "- chitchat：闲聊、问候或与业务无关\n"
    '输出 JSON：{"route": "rag|data|analytics|chitchat", "reason": "一句话原因"}'
)

# 意图中心向量缓存（惰性计算，只在第一次用到语义层时算）
_intent_centers: dict | None = None


def _cosine(a: list[float], b) -> float:
    """余弦相似度。"""
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _get_intent_centers() -> dict:
    """计算每个意图的中心向量（该意图所有示例 embedding 的平均）。"""
    global _intent_centers
    if _intent_centers is None:
        _intent_centers = {}
        for route, examples in _INTENT_EXAMPLES.items():
            vectors = embedder.embed(examples)
            _intent_centers[route] = np.mean(vectors, axis=0)
    return _intent_centers


def heuristic_route(query: str) -> str | None:
    """第 1 层：规则层。关键词正则，识别不了返回 None（升级）。"""
    if re.search(r"政策|退货|售后|保修|配送|运费|会员|积分|权益|规则|流程|无理由", query):
        return "rag"
    if re.search(r"排名|最高|最低|最好|哪个|哪些|对比|趋势|统计|退款率|占比|分析|多少|原因|为什么", query):
        return "analytics"
    if re.search(r"订单|商品|客户|退款|价格|库存|下单|购买|买了", query):
        return "data"
    if re.search(r"你好|谢谢|再见|你是谁|在吗", query):
        return "chitchat"
    return None


def semantic_route(query: str) -> str | None:
    """第 2 层：语义层。embedding 相似度，超过阈值返回意图，否则 None。"""
    if not settings.embedding_ready:
        return None
    try:
        centers = _get_intent_centers()
        q_vec = embedder.embed_query(query)
        best_route, best_sim = None, 0.0
        for route, center in centers.items():
            sim = _cosine(q_vec, center)
            if sim > best_sim:
                best_route, best_sim = route, sim
        if best_sim >= _SEMANTIC_THRESHOLD:
            return best_route
    except Exception:
        pass
    return None


def llm_route(query: str) -> str | None:
    """第 3 层：LLM 兜底。"""
    if not settings.llm_ready:
        return None
    try:
        data = llm.generate_json(
            [{"role": "system", "content": _ROUTE_SYSTEM}, {"role": "user", "content": query}]
        )
        route = data.get("route")
        if route in _VALID_ROUTES:
            return route
    except Exception:
        pass
    return None


def route_query(query: str) -> dict:
    """三层级联路由。返回 {"route": ..., "reason": ...}。"""
    # 第 1 层：规则
    route = heuristic_route(query)
    if route:
        return {"route": route, "reason": "rule"}

    # 第 2 层：语义
    route = semantic_route(query)
    if route:
        return {"route": route, "reason": "semantic"}

    # 第 3 层：LLM 兜底
    route = llm_route(query)
    if route:
        return {"route": route, "reason": "llm"}

    # 全失败：默认闲聊
    return {"route": "chitchat", "reason": "default"}
