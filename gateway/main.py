import logging
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from common.schemas import SearchState, ReasoningResponse
from gateway.core.brain import BVToTEngine
from pydantic import BaseModel
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="BV-ToT Gateway Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
)
#单节点推理实例
_engine = BVToTEngine()


@app.get("/health")
async def health() -> dict:
    """Simple liveness / readiness probe."""
    return {"status": "ok"}

class ReasonRequest(BaseModel):
    question: str
    image_id: str

@app.post("/reason", response_model=ReasoningResponse)
async def reason(request: ReasonRequest) -> ReasoningResponse:
    """Entry point for BV-ToT reasoning requests."""
    #接收问题、图片id、生成任务追踪标识ID、
    question=request.question
    image_id=request.image_id
    trace_id = str(uuid.uuid4())# 生成唯一追踪ID

    # 记录请求信息到日志
    logger.info(
        "Received request trace_id=%s question=%s image_id=%s",
        trace_id,
        question,
        image_id,
    )

    # 初始化节点搜索状态(trace_id、image_id、question、current_depth、max_depth、active_branches、final_answer)，初始时没有活跃分支
    init_state = SearchState(
        trace_id=trace_id,
        question=question,
        image_id=image_id,
        active_branches=[],
    )
    init_state = init_state.dict()

    # 异步调用推理引擎
    # ainvoke：异步将图从「定义」转为「可执行」的步骤
    final_state =await _engine.app.ainvoke(init_state)

    # 获取最终答案和所有推理分支
    answer = final_state.get("final_answer") or "No answer available."
    branches = final_state.get("active_branches") or []

    return ReasoningResponse(
        trace_id=trace_id,
        answer=answer,
        branches=branches,
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # 监听所有网络接口
        port=8000,
        reload=True,  # 开发时启用热重载
        log_level="info"
    )