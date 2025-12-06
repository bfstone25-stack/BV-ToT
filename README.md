# BV-ToT-Reasoning (Enterprise-Style Layout)

This repository shows a production-style, microservice-oriented layout
for a Bi-Verified Tree-of-Thoughts (BV-ToT) reasoning engine.

## Services

- `gateway/` – **The Brain**  
  FastAPI + LangGraph. Orchestrates reasoning, exposes HTTP, calls GPU worker via gRPC.

- `worker/` – **The Muscle**  
  GPU-bound gRPC service. Hosts multimodal models (e.g., LLaVA) and implements verifier RPCs.

- `common/` – **The Library**  
  Shared configuration, pydantic schemas, and protobuf contracts.

- `data_ops/` – **The Factory**  
  PySpark ETL jobs for log analytics and offline monitoring.

- `infra/` – **Infrastructure-as-Code**  
  Local docker-compose stack that simulates a small cluster.

## Quick Start (Local, Single Machine with One GPU)

1. **Generate gRPC stubs (once):**

   ```bash
   cd BV-ToT-reasoning
   python -m grpc_tools.protoc \
       -I. \
       --python_out=. \
       --grpc_python_out=. \
       common/protos/verifier.proto
   ```

   This will create `common/protos/verifier_pb2.py` and `verifier_pb2_grpc.py`.

2. **Start the docker-compose stack:**

   ```bash
   cd infra
   docker-compose up --build
   ```

   - `gateway-node` exposes `http://localhost:8000`
   - `worker-node` exposes gRPC on port `50051`
   - `minio` (S3-compatible) on `9000/9001`
   - `redis` on `6379`

3. **Call the reasoning API:**

   ```bash
   curl -X POST "http://localhost:8000/reason?question=What+is+in+the+image&image_id=demo-image"
   ```

   The current reference implementation will call the GPU worker once,
   wrap the returned text into a single thought step, and return it as
   both the `answer` and the only branch in `branches`.

## Notes

- All comments in the code are written in English for international teams.
- The layout is designed so that the **same codebase** can be deployed
  to:
  - A single-node machine with `docker-compose`; or
  - A Kubernetes cluster, by translating `infra/docker-compose.yml`
    into Helm charts or Kustomize manifests.
