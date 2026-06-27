
import asyncio, logging
from typing import List, Tuple
from config import settings
from schemas import SearchState, ThoughtStep
from services import generator, verifier

logger = logging.getLogger("bv_tot.engine")
logger.setLevel(settings.LOG_LEVEL)

def _threshold_at_depth(t: int, tmax: int) -> float:
    if tmax <= 1: 
        return settings.TAU_T
    return settings.TAU0 + (settings.TAU_T - settings.TAU0) * min(1.0, t / max(1, tmax-1))

class BVToTEngineFallback:
    """Fallback loop when LangGraph is not available."""
    def __init__(self):
        self.alpha = settings.ALPHA_V
        self.beta = settings.BETA_T
        self.gamma = settings.GAMMA_P
        self.delta = settings.DELTA_L

    async def _expand(self, branch: List[ThoughtStep], k: int, step_index: int) -> List[List[ThoughtStep]]:
        context = branch[-1].content if branch else "(Q)"
        cands = await generator.generate_candidates(context, k=k)
        return [branch + [ThoughtStep(step_index=step_index, content=text, score=lm)] for text, lm in cands]

    async def _score_branch(self, image_id: str, branch: List[ThoughtStep]) -> float:
        last = branch[-1]
        hist = [b.content for b in branch[:-1]]
        v_res, t_res, l_res = await asyncio.gather(
            verifier.verify_visual(image_id, last.content),
            verifier.verify_coverage(image_id, last.content),
            verifier.verify_logic(hist, last.content)
        )
        score = (self.alpha * v_res.confidence +
                 self.beta  * t_res.confidence +
                 self.gamma * last.score +
                 self.delta * l_res.confidence)
        if not l_res.is_valid:
            score = 0.0
        last.score = score
        return score

    async def solve(self, init_state: SearchState, *, beam: int, k: int) -> SearchState:
        max_depth = init_state.max_depth or settings.MAX_DEPTH
        frontier: List[List[ThoughtStep]] = init_state.active_branches or [[]]
        depth = 0

        while depth < max_depth:
            depth += 1
            expanded: List[List[ThoughtStep]] = []
            for res in await asyncio.gather(*[self._expand(b, k, depth) for b in frontier]):
                expanded.extend(res)

            tau = _threshold_at_depth(depth-1, max_depth)
            scored: List[Tuple[float, List[ThoughtStep]]] = []
            scores = await asyncio.gather(*[self._score_branch(init_state.image_id, b) for b in expanded])
            for b, s in zip(expanded, scores):
                if s >= tau:
                    scored.append((s, b))
            if not scored:
                break
            scored.sort(key=lambda x: x[0], reverse=True)
            frontier = [b for _, b in scored[:beam]]

        best = max(frontier, key=lambda b: b[-1].score if b else 0.0) if frontier else []
        answer = best[-1].content if best else "I could not find a confident answer."
        return SearchState(
            image_id=init_state.image_id,
            question=init_state.question,
            current_depth=depth,
            max_depth=max_depth,
            active_branches=frontier,
            final_answer=answer,
            trace_id=init_state.trace_id
        )

# LangGraph engine (optional)
LangGraphAvailable = False
try:
    from langgraph.graph import StateGraph, END
    LangGraphAvailable = True
except Exception:
    LangGraphAvailable = False

class BVToTEngineLG:
    def __init__(self):
        self.alpha = settings.ALPHA_V
        self.beta = settings.BETA_T
        self.gamma = settings.GAMMA_P
        self.delta = settings.DELTA_L
        self.app = self._build_graph()

    async def _expand(self, branch: List[ThoughtStep], k: int, step_index: int) -> List[List[ThoughtStep]]:
        context = branch[-1].content if branch else "(Q)"
        cands = await generator.generate_candidates(context, k=k)
        return [branch + [ThoughtStep(step_index=step_index, content=text, score=lm)] for text, lm in cands]

    async def _score_branch(self, image_id: str, branch: List[ThoughtStep]) -> float:
        last = branch[-1]
        hist = [b.content for b in branch[:-1]]
        v_res, t_res, l_res = await asyncio.gather(
            verifier.verify_visual(image_id, last.content),
            verifier.verify_coverage(image_id, last.content),
            verifier.verify_logic(hist, last.content)
        )
        score = (self.alpha * v_res.confidence +
                 self.beta  * t_res.confidence +
                 self.gamma * last.score +
                 self.delta * l_res.confidence)
        if not l_res.is_valid:
            score = 0.0
        last.score = score
        return score

    def _build_graph(self):
        workflow = StateGraph(SearchState)

        async def node_generate(state: SearchState):
            new_branches = []
            step_index = state.current_depth + 1
            tasks = [self._expand(b, settings.CANDIDATES_PER_STEP, step_index) for b in state.active_branches or [[]]]
            for res in await asyncio.gather(*tasks):
                new_branches.extend(res)
            state.active_branches = new_branches
            state.current_depth = step_index
            return state

        async def node_verify_prune(state: SearchState):
            tau = _threshold_at_depth(state.current_depth - 1, state.max_depth or settings.MAX_DEPTH)
            scored = []
            scores = await asyncio.gather(*[self._score_branch(state.image_id, b) for b in state.active_branches])
            for b, s in zip(state.active_branches, scores):
                if s >= tau:
                    scored.append((s, b))
            scored.sort(key=lambda x: x[0], reverse=True)
            state.active_branches = [b for _, b in scored[:settings.BEAM_SIZE]]
            return state

        def cond(state: SearchState):
            if state.current_depth >= (state.max_depth or settings.MAX_DEPTH):
                return "end"
            if not state.active_branches:
                return "end"
            return "continue"

        workflow.add_node("generate", node_generate)
        workflow.add_node("verify_prune", node_verify_prune)
        workflow.set_entry_point("generate")
        workflow.add_edge("generate", "verify_prune")
        workflow.add_conditional_edges("verify_prune", cond, {"continue": "generate", "end": END})
        return workflow.compile()

    async def solve(self, init_state: SearchState, *, beam: int, k: int) -> SearchState:
        # Use LangGraph app (invoke returns dict or object depending on version; normalize)
        final_state = await self.app.invoke(init_state)
        # Normalize outcome
        out = final_state if isinstance(final_state, SearchState) else SearchState(**final_state)
        if out.active_branches:
            best = max(out.active_branches, key=lambda b: b[-1].score if b else 0.0)
            out.final_answer = best[-1].content if best else "I could not find a confident answer."
        else:
            out.final_answer = "I could not find a confident answer."
        return out

# Factory
engine = BVToTEngineLG() if LangGraphAvailable else BVToTEngineFallback()
