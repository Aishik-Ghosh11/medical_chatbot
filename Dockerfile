FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py chatbot.py store_index.py download_model.py pytest.ini ./
COPY src ./src
COPY templates ./templates
COPY static ./static

# The LLM binary (~4 GB) and the FAISS index are not baked into the image;
# mount them so the image stays small and models stay swappable:
#   docker run -p 5000:5000 \
#     -v $(pwd)/model:/app/model \
#     -v $(pwd)/vectorstore:/app/vectorstore \
#     -v $(pwd)/data:/app/data medichat
EXPOSE 5000

# One worker with threads: the 4 GB LLM is held in RAM exactly once, and
# CTransformers releases the GIL during inference so threads can serve
# concurrent requests. --timeout covers long generations.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "180", \
     "--access-logfile", "-", "--bind", "0.0.0.0:5000", "app:app"]
