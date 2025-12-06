from langgraph.graph import StateGraph, END

from common.schemas import SearchState
from gateway.core.orchestration import BVToTOrchestrator


class BVToTEngine:
    """LangGraph-based execution engine for BV-ToT."""

    def __init__(self) -> None:
        self._planner = BVToTOrchestrator()
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(SearchState)
        graph.add_node("reason", self._node_reason)
        graph.set_entry_point("reason")
        graph.add_edge("reason", END)
        return graph.compile()

    async def _node_reason(self, state: SearchState) -> dict:
        updated = await self._planner.run_single_step(state)
        return {
            "current_depth": updated.current_depth,
            "active_branches": updated.active_branches,
            "final_answer": updated.final_answer,
        }

    @property
    def app(self):
        return self._graph
