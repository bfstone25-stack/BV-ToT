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

    def __init__(self) -> None:
        self._gpu_client = GPUClusterClient()

    async def run_single_step(self, state: SearchState) -> SearchState:
        hypothesis = state.question
        resp = await self._gpu_client.verify_visual(
            image_id=state.image_id,
            hypothesis=hypothesis,
        )

        if resp is None:
            feedback = "GPU worker unavailable; returning fallback answer."
            confidence = 0.0
        else:
            feedback = resp.feedback
            confidence = float(resp.confidence)

        step = ThoughtStep(
            step_index=state.current_depth + 1,
            content=feedback,
            score=confidence,
        )

        new_branches: List[List[ThoughtStep]] = [[step]]
        state.current_depth += 1
        state.active_branches = new_branches
        state.final_answer = feedback
        return state
