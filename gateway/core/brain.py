from langgraph.graph import StateGraph, END
from common.schemas import SearchState
from gateway.core.orchestration import BVToTOrchestrator


class BVToTEngine:
    """LangGraph-based execution engine for BV-ToT."""
    """复杂的多步问题求解
    树状推理过程"""
    def __init__(self) -> None:
        self._planner = BVToTOrchestrator()# 创建计划器/协调器，推理。初始化一个推理树（执行推理）
        self._graph = self._build_graph()# 返回编译好的构建状态图实例（构建图）
        self.max_depth = 3          # 最多思考 3 步
        self.beam_size = 2          # 每轮保留 2 个最优分支
        self.threshold = 0.5        # 验证最低分数
        self.num_candidates = 8     # 每步生成 K=8 个候选思维
        self.alpha = 0.3  # Vision→Text 验证权重
        self.beta = 0.3  # Text→Vision 验证权重
        self.gamma = 0.2  # 生成概率 logP 权重
        self.delta = 0.2  # 逻辑一致性验证权重
    #单节点结构
    def _build_graph(self):
        graph = StateGraph(SearchState)# 创建langgraph状态图，使用SearchState作为状态类型：dict类型
        graph.add_node("reason", self._node_reason)# 添加"reason"节点（节点属性：当前深度、活跃分支、最终答案），推理逻辑为单步推理
        graph.set_entry_point("reason")# 设置入口节点（'reason'）
        graph.add_edge("reason", END)# 添加边：从reason节点直接到end
        return graph.compile()# 编译图

    #调用planner执行单步推理
    # async def _node_reason(self, state: SearchState) -> dict:
    #     updated = await self._planner.run_single_step(state)#执行单步推理
    #     return {
    #         "current_depth": updated.current_depth,
    #         "active_branches": updated.active_branches,
    #         "final_answer": updated.final_answer,
    #     }
    #调用planner执行多步推理
    async def _node_reason(self, state: SearchState) -> dict:
        updated = await self._planner.run_single_step(state)  # 执行单步推理生成8个答案
        updated = await self._planner.run_multiple_step(updated)#执行多步推理
        return {
            "current_depth": updated.current_depth,
            "active_branches": updated.active_branches,
            "final_answer": updated.final_answer,
        }

    @property
    def app(self):
        return self._graph
