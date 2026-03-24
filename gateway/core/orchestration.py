import logging
from typing import List

from common.schemas import SearchState, ThoughtStep
from gateway.adapters.grpc_client import GPUClusterClient

logger = logging.getLogger(__name__)


class BVToTOrchestrator:
    """High-level reasoning orchestration for BV-ToT.

    In a full implementation this class would:
    - Expand the frontier with candidate thoughts from a generator.
    - Call multiple verifiers on each candidate.
    - Compute unified scores and prune the tree.

    Here we demonstrate a single call to the GPU worker and wrap its
    feedback as a one-step reasoning chain.
    """
    """BV-ToT 的高级推理编排。
    在完整实现中，该类将会：
    - 从生成器中扩展候选思路的前沿。
    - 对每个候选进行多重验证。
    - 计算统一得分并修剪树。
    这里我们演示对 GPU 工作器的一次调用，并将其反馈包装为一步推理链。"""
    def __init__(self) -> None:
        self._gpu_client = GPUClusterClient()#管理分布式 GPU 资源的高级客户端

    async def run_single_step(self, state: SearchState) -> SearchState:
        #文本问题
        hypothesis = state.question

        # v_v(采用分布式GPU集群)
        # 验证文本特征是否有图片支持)
        resp = await self._gpu_client.verify_visual(
            image_id=state.image_id,
            hypothesis=hypothesis,
        )

        # GPU服务不可用时的备用方案，GPU不可用时，返回置信度为0，否则返回候选答案和置信度
        #GPU集群返回包含feedback和confidence的响应
        if resp is None:
            feedback = "GPU worker unavailable; returning fallback answer."
            confidence = 0.0
        else:
            feedback = resp.feedback #文本答案
            confidence = float(resp.confidence)

        # 创建结构化的推理步骤记录
        # step_index: 表示推理的深度（第几步）
        # score: 置信度作为该步骤的质量评分
        step = ThoughtStep(
            step_index=state.current_depth + 1,#深度
            content=feedback,#返回的答案文本
            score=confidence,#得分
        )

        #推理验证完成，将这步结果更新到新的分支中，将分支更新到节点状态中
        new_branches: List[List[ThoughtStep]] = [[step]]
        state.current_depth += 1
        state.active_branches = new_branches
        state.final_answer = feedback
        return state
