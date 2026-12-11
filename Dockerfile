FROM python:3.11-slim

WORKDIR /app

# 先复制依赖清单（利用 Docker 层缓存，依赖没变就不用重装）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再复制代码、数据、项目配置
COPY src/ ./src/
COPY data/seed/ ./data/seed/
COPY pyproject.toml .
RUN pip install -e .

EXPOSE 8000

# 注意：.env 不要 COPY 进镜像（密钥应在运行时通过 -e 注入）
CMD ["uvicorn", "agentic_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
