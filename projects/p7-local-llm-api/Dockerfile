# P7 API gateway (llama backend). Pin the base image by digest in production: python:3.11-slim@sha256:<digest>
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backends.py server.py ./
# llmlab is optional (GPU metrics); without it the gpu gauges stay empty
ENV P7_BACKEND=llama P7_UPSTREAM=http://llama:8080
EXPOSE 8000
USER nobody
CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "8000"]
