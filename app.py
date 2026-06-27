
import time, uuid, logging
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from schemas import SolveRequest, SolveResponse, SearchState
from config import settings
from brain import engine

logger = logging.getLogger("bv_tot.app")
logger.setLevel(settings.LOG_LEVEL)

app = FastAPI(title="BV-ToT Reasoning Engine", version="1.1.0")

def mask_pii(text: str) -> str:
    for token in ["身份证号", "电话", "手机", "手机号"]:
        text = text.replace(token, "[MASKED]")
    return text

@app.post("/solve", response_model=SolveResponse)
async def solve(req: SolveRequest):
    t0 = time.time()
    trace_id = str(uuid.uuid4())
    question = mask_pii(req.question)

    init_state = SearchState(
        image_id=req.image_id,
        question=question,
        current_depth=0,
        max_depth=req.max_depth or settings.MAX_DEPTH,
        active_branches=[[]],
        trace_id=trace_id
    )

    final_state = await engine.solve(init_state,
                                     beam=req.beam_size or settings.BEAM_SIZE,
                                     k=settings.CANDIDATES_PER_STEP)

    duration = time.time() - t0
    chain = [s.content for s in (final_state.active_branches[0] if final_state.active_branches else [])]

    resp = SolveResponse(
        answer=final_state.final_answer or "",
        trace_id=trace_id,
        latency=duration,
        reasoning_chain=chain
    )
    return JSONResponse(resp.model_dump())
