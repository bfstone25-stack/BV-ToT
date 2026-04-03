FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

WORKDIR /app

COPY requirements.txt .

# Important: Install ALL runtime dependencies
RUN pip install --no-cache-dir \
    grpcio grpcio-tools protobuf \
    transformers accelerate bitsandbytes \
    
    pydantic pydantic-settings \
    orjson uvloop \
    sentencepiece \
    numpy \
    boto3 pillow

# Copy code AFTER dependencies (improves Docker caching)
COPY common/ /app/common/
COPY worker/ /app/worker/


ENV PYTHONPATH=/app

EXPOSE 50051

CMD ["python", "worker/server.py"]
