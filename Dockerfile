FROM python:3.12-slim
WORKDIR /app
# CPU torch: serving only embeds one query at a time; answers come from Ollama (LLM_URL), on the GPU
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# bake the embedder into the image so the first query isn't a download
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5')"
COPY sb sb
COPY static static
COPY app.py build_data.sh ./
ENV PORT=8080
EXPOSE 8080
# data/ is a volume (a local folder, or a GCS bucket on Cloud Run). The first start downloads and
# indexes; later starts find the files and go straight to serving. No API key is needed.
CMD ./build_data.sh && uvicorn app:app --host 0.0.0.0 --port $PORT
