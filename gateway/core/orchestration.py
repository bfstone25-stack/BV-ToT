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

    async def _run_single_step(self, state: SearchState, branch: List[ThoughtStep], prompt: str):
        # 生成
        resp = await self._gpu_client.inference(
            image_id=state.image_id,
            hypothesis=prompt
        )
        hypothesis = resp.content.strip()

        # 三大验证
        vv = await self._gpu_client.verify_visual(image_id=state.image_id, hypothesis=hypothesis)
        vt = await self._gpu_client.verify_textvisioncoverage(image_id=state.image_id, text=hypothesis)
        vl = await self._gpu_client.verify_logical_consistency(history=[s.content for s in branch],
                                                               hypothesis=hypothesis)

        if not vv or not vt or not vl:
            return None

        # 总分
        score = self.alpha * vv.confidence + self.beta * vt.confidence + self.gamma * 1.0 + self.delta * vl.confidence

        if score >= self.threshold:
            return ThoughtStep(
                step_index=state.current_depth + 1,
                content=hypothesis,
                score=score
            )
        return None

    async def run_multiple_step(self, state: SearchState) -> SearchState:
        """
        🔥 自迭代主函数：自己推理、自己推进、自己结束
        """
        # ============================
        # 终止条件：达到最大深度 → 输出答案
        # ============================
        if state.current_depth >= state.max_depth:
            if state.active_branches:
                best = max(state.active_branches, key=lambda x: x[-1].score)
                state.final_answer = best[-1].content
            return state

        # ============================
        # 自迭代核心：当前深度推理一步
        # ============================
        new_branches = []

        # 遍历当前所有活跃分支
        for branch in state.active_branches:
            # 拼接上下文（问题 + 推理链）
            prompt = self._build_prompt(state.question, branch)

            # 每个分支生成 num_candidates 个候选
            for _ in range(self.num_candidates):
                step = await self._run_single_step(state, branch, prompt)
                if step:
                    new_branches.append(branch + [step])

        # ============================
        # 剪枝：保留 Top beam_size
        # ============================
        if new_branches:
            new_branches = sorted(new_branches, key=lambda x: x[-1].score, reverse=True)
            state.active_branches = new_branches[:self.beam_size]
        else:
            state.active_branches = []

        # ============================
        # 深度 +1
        # ============================
        state.current_depth += 1
        return await self.run_multiple_step(state)

    def _build_prompt(self, question: str, branch: List[ThoughtStep]) -> str:
        """
        🔥 最关键：拼接 问题 + 推理链
        """
        # 把整条推理链转成文字
        reasoning = "\n".join([f"{i + 1}. {s.content}" for i, s in enumerate(branch)])

        prompt = f"""
    请根据图片信息，一步步推理回答问题。
    
    问题：{question}
    
    已有的推理过程：
    {reasoning if reasoning else "开始推理"}
    
    请继续下一步思考：
    """
        return prompt