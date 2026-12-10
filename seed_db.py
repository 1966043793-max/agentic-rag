"""一次性脚本：把 data/seed/*.json 导入 SQLite 数据库。

用法：python seed_db.py
之后 data_store.py 会从数据库查询，不再读内存 JSON。
"""
import json
from pathlib import Path

from agentic_rag.db import (
    Base,
    Customer,
    Order,
    OrderItem,
    Product,
    Refund,
    SessionLocal,
    engine,
)


def seed() -> None:
    seed_dir = Path("data/seed")

    products = json.loads((seed_dir / "products.json").read_text(encoding="utf-8"))
    customers = json.loads((seed_dir / "customers.json").read_text(encoding="utf-8"))
    orders = json.loads((seed_dir / "orders.json").read_text(encoding="utf-8"))
    refunds = json.loads((seed_dir / "refunds.json").read_text(encoding="utf-8"))

    # 建表（如果不存在）
    Base.metadata.create_all(engine)

    session = SessionLocal()
    try:
        # 清空旧数据（保证可重复运行）
        session.query(OrderItem).delete()
        session.query(Refund).delete()
        session.query(Order).delete()
        session.query(Customer).delete()
        session.query(Product).delete()

        for p in products:
            session.add(Product(**p))
        for c in customers:
            session.add(Customer(**c))
        for o in orders:
            items = o.pop("items", [])          # 把 items 拆出来，单独插 order_items 表
            session.add(Order(**o))
            for item in items:
                session.add(OrderItem(order_id=o["order_id"], **item))
        for r in refunds:
            session.add(Refund(**r))

        session.commit()
        print(
            f"导入完成：{len(products)} 商品, {len(orders)} 订单, "
            f"{len(customers)} 客户, {len(refunds)} 退款"
        )
    finally:
        session.close()


if __name__ == "__main__":
    seed()
