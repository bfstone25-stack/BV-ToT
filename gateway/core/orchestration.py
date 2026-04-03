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
        self.max_depth = 3          # 最多思考 3 步
        self.beam_size = 2          # 每轮保留 2 个最优分支
        self.threshold = 0.35        # 验证最低分数
        self.num_candidates = 3     # 每步生成 K=8 个候选思维
        self.alpha = 0.3  # Vision→Text 验证权重
        self.beta = 0.3  # Text→Vision 验证权重
        self.gamma = 0.2  # 生成概率 logP 权重
        self.delta = 0.2  # 逻辑一致性验证权重

    async def _run_single_step(self, state: SearchState, branch: List[ThoughtStep], prompt: str):
        # 生成
        resp = await self._gpu_client.inference(image_id=state.image_id, prompt=prompt)
        answer = resp.text.strip()
        if "ASSISTANT:" in answer:
            answer = answer.split("ASSISTANT:")[-1].strip()
        reasoning = "\n".join([f"{i + 1}. {s.content}" for i, s in enumerate(branch)])#上一步的推理
        # 三大验证
        vv = await self._gpu_client.verify_visual(image_id=state.image_id, hypothesis=answer)
        vt = await self._gpu_client.verify_textvisioncoverage(image_id=state.image_id, text=answer)
        history_list = [s.content for s in branch]
        if history_list:
            history_str = "\n".join(history_list)  # 用换行连接
        else:
            history_str = ""  # 空字符串
        vl = await self._gpu_client.verify_logical_consistency(history=reasoning,
                                                               hypothesis=answer)

        if not vv or not vt or not vl:
            return None

        # 总分
        # score = self.alpha * vv.confidence + self.beta * vt.confidence + self.gamma * 1.0 + self.delta * vl.confidence
        score = 0.3*vv.confidence + 0.3 * vt.confidence + 0.3* vl.confidence
        if score >= self.threshold:
            return ThoughtStep(
                step_index=state.current_depth + 1,
                content=answer,
                score=score
            )
        return None

    async def run_multiple_step(self, state: SearchState) -> SearchState:
        """
        🔥 自迭代主函数：自己推理、自己推进、自己结束
        """
        if not state.active_branches:
            state.active_branches = [[]]  # 一条空路径，代表推理起点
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
        最关键：拼接 问题 + 推理链
        """
        reasoning = "\n".join([f"{i + 1}. {s.content}" for i, s in enumerate(branch)])
        # 把整条推理链转成文字
        prompt =(
            "USER: <image>\n"
            f"Question: {question}\n\n"  # 只出现一次
            f"Current reason: {reasoning}\n\n"
            "Based on the image and current reason, provide one clear reasoning step.\n"
            "ASSISTANT: "
        )
        return prompt