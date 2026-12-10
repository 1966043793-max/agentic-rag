"""数据库层：用 SQLAlchemy 定义关系模型，替代内存 DataStore。

说明：这里的类（Product/Order/...）是「数据库表模型」（SQLAlchemy），
与 models.py 里的「数据校验模型」（Pydantic）职责不同、分属两个模块。

关系设计：
  - 一个订单 Order 有多个商品明细 OrderItem（一对多）
  - tags / preferences / specs 这类结构，用 JSON 列存储
"""
from __future__ import annotations

from sqlalchemy import JSON, Column, Float, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from .config import settings

Base = declarative_base()

# 数据库连接：默认 SQLite，换成 PostgreSQL 只改这一行
#   SQLite:     sqlite:///data/ecommerce.db
#   PostgreSQL: postgresql://user:password@localhost/dbname
DATABASE_URL = f"sqlite:///{settings.data_dir / 'ecommerce.db'}"

engine = create_engine(DATABASE_URL, echo=False)  # echo=True 可看到执行的 SQL
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Product(Base):
    __tablename__ = "products"

    product_id = Column(String, primary_key=True)
    name = Column(String)
    category = Column(String)
    brand = Column(String)
    price = Column(Float)
    stock = Column(Integer)
    specs = Column(JSON)


class Order(Base):
    __tablename__ = "orders"

    order_id = Column(String, primary_key=True)
    customer_id = Column(String, index=True)   # 加索引，按客户查订单会快
    total_amount = Column(Float)
    status = Column(String, index=True)        # 加索引，按状态查会快
    created_at = Column(String)
    shipping_address = Column(String)

    items = relationship("OrderItem", back_populates="order")  # 一对多


class OrderItem(Base):
    __tablename__ = "order_items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    order_id = Column(String, ForeignKey("orders.order_id"))  # 外键指向订单
    product_id = Column(String)
    product_name = Column(String)
    quantity = Column(Integer)
    unit_price = Column(Float)

    order = relationship("Order", back_populates="items")


class Customer(Base):
    __tablename__ = "customers"

    customer_id = Column(String, primary_key=True)
    name = Column(String)
    level = Column(String)
    tags = Column(JSON)
    preferences = Column(JSON)
    joined_at = Column(String)


class Refund(Base):
    __tablename__ = "refunds"

    refund_id = Column(String, primary_key=True)
    order_id = Column(String)
    customer_id = Column(String)
    product_id = Column(String)
    reason = Column(String)
    amount = Column(Float)
    status = Column(String)
    created_at = Column(String)


def create_db(engine):
    """建表（如果表不存在）。"""
    Base.metadata.create_all(engine)
