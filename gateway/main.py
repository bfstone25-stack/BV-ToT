import logging
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from common.schemas import SearchState, ReasoningResponse
from gateway.core.brain import BVToTEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="BV-ToT Gateway Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
)

_engine = BVToTEngine()


@app.get("/health")
async def health() -> dict:
    """Simple liveness / readiness probe."""
    return {"status": "ok"}


@app.post("/reason", response_model=ReasoningResponse)
async def reason(question: str, image_id: str) -> ReasoningResponse:
    """Entry point for BV-ToT reasoning requests."""
    trace_id = str(uuid.uuid4())
    logger.info(
        "Received request trace_id=%s question=%s image_id=%s",
        trace_id,
        question,
        image_id,
    )

    init_state = SearchState(
        trace_id=trace_id,
        question=question,
        image_id=image_id,
        active_branches=[],
    )
    final_state = await _engine.app.ainvoke(init_state)

    answer = final_state.get("final_answer") or "No answer available."
    branches = final_state.get("active_branches") or []

    return ReasoningResponse(
        trace_id=trace_id,
        answer=answer,
        branches=branches,
    )
