FROM python:3.11-slim
RUN useradd -m -u 1000 user && mkdir /app && chown user /app
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
COPY --chown=user . .
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
