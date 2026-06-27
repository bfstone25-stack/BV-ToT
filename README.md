
# BV-ToT (Bi-Verified Tree-of-Thoughts) — Production-Ready Skeleton

This repository provides a **production-quality skeleton** of the BV-ToT multimodal reasoning engine:
- **Bidirectional verification** (vision→text & coverage/text→vision) + **logic consistency pruning**.
- **Async orchestration** with beam search and early pruning.
- **Configurable backends**: **gRPC** and **LangGraph** are supported when installed; otherwise **safe fallbacks** keep the app runnable.
- **Caching layer** with Redis (optional) and an in-memory TTL fallback.
- **FastAPI** service exposing a `/solve` endpoint.

> ✅ Runs out-of-the-box with mock backends.  
> 🛰️ If you have gRPC services and LangGraph installed, the engine will **auto-enable** them.

## Quick Start

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Test:
```bash
curl -X POST 'http://localhost:8000/solve'   -H 'Content-Type: application/json'   -d '{"question":"这张图在说什么？","image_id":"demo_image_001"}'
```

## Enable gRPC Verifiers
1) Edit `config.py` to set `VERIFIER_BACKEND="grpc"` and `VERIFIER_GRPC_TARGET="localhost:50051"`.
2) Compile protobuf stubs:
```bash
python -m grpc_tools.protoc -I protos --python_out=. --grpc_python_out=. protos/verifier.proto
```
This generates `verifier_pb2.py` and `verifier_pb2_grpc.py` next to `services.py`.

## Enable LangGraph Orchestration
If `langgraph` is installed, the engine will use a **LangGraph state machine**. Otherwise it falls back to a built-in loop.
You can force-enable by installing:
```bash
pip install langgraph
```

## Project Structure
```
bv_tot_project/
├── app.py              # FastAPI service
├── brain.py            # BV-ToT orchestration (LangGraph if available; fallback loop)
├── config.py           # Centralized settings
├── memory_layer.py     # Redis + in-memory TTL cache
├── schemas.py          # Data contracts (Pydantic)
├── services.py         # Generator & Verifier services (Mock + gRPC)
├── protos/
│   └── verifier.proto  # gRPC service contract
├── requirements.txt
└── README.md
```

## Notes
- **Observability**: consistent logging, trace IDs, latency timing.
- **Safety**: strict timeouts; graceful degradation on backend failures; defensive defaults.
- **Performance**: async `gather` for parallel verification; early pruning; beam-width & depth caps; thresholds ramp with depth.

© 2025 BV-ToT Reference. MIT License.
