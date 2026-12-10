"""数据仓库：从数据库查询（替代原来的内存 JSON 加载）。

查询接口保持不变，只是底层从「内存列表」换成了「SQLAlchemy 查数据库」，
上层 tools.py 无需任何改动。
"""
from __future__ import annotations

from sqlalchemy import func

from .db import (
    SessionLocal,
    Customer as CustomerRow,
    Order as OrderRow,
    OrderItem as OrderItemRow,
    Product as ProductRow,
    Refund as RefundRow,
)
from .models import Customer, Order, OrderItem, Product, Refund


# ---- 转换：SQLAlchemy 行对象 → Pydantic 模型（供上层使用）----
def _to_product(row: ProductRow) -> Product:
    return Product(
        product_id=row.product_id, name=row.name, category=row.category,
        brand=row.brand, price=row.price, stock=row.stock, specs=row.specs or {},
    )


def _to_order(row: OrderRow) -> Order:
    return Order(
        order_id=row.order_id, customer_id=row.customer_id,
        items=[OrderItem(product_id=i.product_id, product_name=i.product_name,
                         quantity=i.quantity, unit_price=i.unit_price)
               for i in row.items],
        total_amount=row.total_amount, status=row.status,
        created_at=row.created_at, shipping_address=row.shipping_address,
    )


def _to_customer(row: CustomerRow) -> Customer:
    return Customer(
        customer_id=row.customer_id, name=row.name, level=row.level,
        tags=row.tags or [], preferences=row.preferences or {}, joined_at=row.joined_at,
    )


def _to_refund(row: RefundRow) -> Refund:
    return Refund(
        refund_id=row.refund_id, order_id=row.order_id, customer_id=row.customer_id,
        product_id=row.product_id, reason=row.reason, amount=row.amount,
        status=row.status, created_at=row.created_at,
    )


class DataStore:
    """商品 / 订单 / 客户 / 退款的数据仓库，底层走数据库。"""

    # ---- 单点查询 ----
    def get_product(self, product_id: str) -> Product | None:
        with SessionLocal() as s:
            row = s.get(ProductRow, product_id)
            return _to_product(row) if row else None

    def get_order(self, order_id: str) -> Order | None:
        with SessionLocal() as s:
            row = s.get(OrderRow, order_id)
            return _to_order(row) if row else None

    def get_customer(self, customer_id: str) -> Customer | None:
        with SessionLocal() as s:
            row = s.get(CustomerRow, customer_id)
            return _to_customer(row) if row else None

    # ---- 列表查询 ----
    def list_orders(self, customer_id: str | None = None, status: str | None = None) -> list[Order]:
        with SessionLocal() as s:
            q = s.query(OrderRow)
            if customer_id:
                q = q.filter(OrderRow.customer_id == customer_id)
            if status:
                q = q.filter(OrderRow.status == status)
            return [_to_order(r) for r in q.all()]

    def list_products(self, category: str | None = None, keyword: str | None = None) -> list[Product]:
        with SessionLocal() as s:
            q = s.query(ProductRow)
            if category:
                q = q.filter(ProductRow.category == category)
            if keyword:
                q = q.filter(
                    ProductRow.name.contains(keyword) | ProductRow.brand.contains(keyword)
                )
            return [_to_product(r) for r in q.all()]

    def list_refunds(
        self, product_id: str | None = None, customer_id: str | None = None
    ) -> list[Refund]:
        with SessionLocal() as s:
            q = s.query(RefundRow)
            if product_id:
                q = q.filter(RefundRow.product_id == product_id)
            if customer_id:
                q = q.filter(RefundRow.customer_id == customer_id)
            return [_to_refund(r) for r in q.all()]

    # ---- 聚合分析（用 SQL GROUP BY 实现，替代原来的 Python 循环）----
    def refund_rate_by_product(self) -> list[dict]:
        """统计每个商品的退款率 = 退款单数 / 售出件数。"""
        with SessionLocal() as s:
            refund_counts = dict(
                s.query(RefundRow.product_id, func.count())
                .group_by(RefundRow.product_id).all()
            )
            # 售出数来自 order_items（商品明细）。天猫订单是订单级数据、无 items，
            # 所以这里为空；生产数据有商品明细时，该 SQL 会自动生效。
            sold_counts = dict(
                s.query(OrderItemRow.product_id, func.sum(OrderItemRow.quantity))
                .group_by(OrderItemRow.product_id).all()
            )
            rows = []
            for pid, sold in sold_counts.items():
                product = self.get_product(pid)
                rows.append({
                    "product_id": pid,
                    "product_name": product.name if product else pid,
                    "sold": sold,
                    "refunds": refund_counts.get(pid, 0),
                    "refund_rate": round(refund_counts.get(pid, 0) / sold, 4),
                })
            return sorted(rows, key=lambda x: x["refund_rate"], reverse=True)

    def sales_by_category(self) -> list[dict]:
        """按品类统计销售额，用 JOIN + GROUP BY。"""
        with SessionLocal() as s:
            rows = (
                s.query(ProductRow.category, func.sum(OrderItemRow.unit_price * OrderItemRow.quantity))
                .join(OrderItemRow, ProductRow.product_id == OrderItemRow.product_id)
                .group_by(ProductRow.category)
                .all()
            )
            return [{"category": cat, "sales": round(total, 2)} for cat, total in rows]


# 模块级单例，供工具层直接使用
store = DataStore()
