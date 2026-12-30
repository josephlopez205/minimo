FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY product/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY product/__init__.py product/api.py product/business-case.md product/model-card.md product/
COPY product/assets product/assets
COPY product/web product/web
# Listens on $PORT, or 80 when it is not set (the port Vercel routes to by default).
EXPOSE 80
CMD ["python", "-m", "product.api"]
