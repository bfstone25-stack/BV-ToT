"""
BV-ToT LangGraph Execution Engine / BV-ToT LangGraph 执行引擎

This module wires the two orchestration phases into a proper LangGraph
state-machine graph with three nodes and a conditional loop edge.
本模块把两个编排阶段连接成一个完整的 LangGraph 状态机图，
包含三个节点和一条条件回环边。

Graph topology / 图的拓扑结构：

    ┌──────────────────────────────────────────────────────┐
    │                                                      │
    ▼                                                      │
  [generate] ──→ [verify_and_score] ──→ (router) ─"continue"─┘
                                              │
                                           "end"
                                              │
                                             END

Why this shape? / 为什么是这种结构？
  The design doc's core insight is "forced external supervision at every
  step." By making Generate and VerifyAndScore two distinct nodes:
  设计文档的核心思想是"每一步都强制外部监督"。通过把 Generate 和
  VerifyAndScore 变成两个独立节点：

  1. Traceability: every step shows up separately in Jaeger spans.
     可追踪性：每一步在 Jaeger 里都有单独的 span，清晰可见。

  2. Forced gate: the model CANNOT skip verification — the graph topology
     makes it structurally impossible.
     强制关卡：模型无法跳过验证——图的拓扑结构在结构上保证了这一点。

  3. Terminates deterministically: the router only routes to END when
     final_answer is set (max_depth reached or all branches pruned).
     确定性终止：router 只在 final_answer 被设置时才路由到 END。

LangGraph node convention / LangGraph 节点约定：
  Node functions receive the current state as a dict and MUST return a dict
  of only the fields that changed. LangGraph merges the returned dict into
  the current state automatically.
  节点函数接收当前状态（dict 格式），必须返回一个只包含已变更字段的 dict。
  LangGraph 会自动把返回的 dict 合并进当前状态。
"""
import logging
from typing import Literal

from langgraph.graph import StateGraph, END

from common.schemas import SearchState
from gateway.core.orchestration import BVToTOrchestrator

logger = logging.getLogger(__name__)


class BVToTEngine:
    """
    LangGraph-based execution engine for the full BV-ToT search loop.
    基于 LangGraph 的完整 BV-ToT 搜索循环执行引擎。

    Public surface / 公共接口：
      engine.app  — the compiled LangGraph app, used by gateway/main.py
                    编译好的 LangGraph 应用，供 gateway/main.py 调用
    """

    def __init__(self) -> None:
        # Orchestrator holds all search logic and verifier calls
        # 编排器持有所有搜索逻辑和验证器调用
        self._orchestrator = BVToTOrchestrator()
        # Build and compile the graph once at startup
        # 启动时构建并编译一次图，之后复用同一个编译实例
        self._graph = self._build_graph()

    # ─────────────────────────────────────────────────────────────────────────
    # Graph construction / 图的构建
    # ─────────────────────────────────────────────────────────────────────────

    def _build_graph(self):
        """
        Wire up the three-node LangGraph state machine.
        把三个节点连线成完整的 LangGraph 状态机。

        Node order / 节点顺序:
          entry → generate → verify_and_score → [router] → continue/END
        """
        graph = StateGraph(SearchState)

        # ── Register nodes / 注册节点 ──────────────────────────────────────
        # Node 1: Generate candidates for every active branch
        # 节点 1：为每条活跃分支生成候选答案
        graph.add_node("generate", self._node_generate)

        # Node 2: Run verifiers, score, prune; advance depth; set final_answer when done
        # 节点 2：运行验证器、打分、剪枝；推进深度；完成时设置 final_answer
        graph.add_node("verify_and_score", self._node_verify_and_score)

        # ── Wire edges / 连接边 ──────────────────────────────────────────────
        # The entry point is always Generate
        # 入口始终是 Generate 节点
        graph.set_entry_point("generate")

        # Generate always flows into VerifyAndScore (unconditional)
        # Generate 无条件地流向 VerifyAndScore
        graph.add_edge("generate", "verify_and_score")

        # After VerifyAndScore, check whether the search is done
        # VerifyAndScore 之后，用 router 判断搜索是否结束
        graph.add_conditional_edges(
            "verify_and_score",
            self._routing,
            {
                "continue": "generate",  # Not done yet → next depth round / 未完成 → 下一层
                "end": END,              # Done → return result / 完成 → 返回结果
            },
        )

        return graph.compile()

    # ─────────────────────────────────────────────────────────────────────────
    # Node functions / 节点函数
    # ─────────────────────────────────────────────────────────────────────────

    async def _node_generate(self, state: SearchState) -> dict:
        """
        LangGraph 'generate' node — calls Phase 1 of the orchestrator.
        LangGraph 'generate' 节点——调用编排器的第一阶段（生成）。

        In LangGraph 1.x, state is already a SearchState instance (not a raw dict).
        LangGraph 1.x 中，state 直接是 SearchState 实例，不需要再转换。
        Returns only the changed fields; LangGraph merges them automatically.
        只返回变化的字段，LangGraph 自动合并。
        """
        updated = await self._orchestrator.generate_candidates(state)

        logger.debug(
            "generate node done / 生成节点完成: depth=%d pending=%d",
            updated.current_depth, len(updated.pending_candidates),
        )

        # Return only the fields that changed — LangGraph merges these in
        # 只返回变化的字段，LangGraph 会自动合并
        return {
            "pending_candidates": updated.pending_candidates,
            "active_branches": updated.active_branches,
        }

    async def _node_verify_and_score(self, state: SearchState) -> dict:
        """
        LangGraph 'verify_and_score' node — calls Phase 2 of the orchestrator.
        LangGraph 'verify_and_score' 节点——调用编排器的第二阶段（验证与剪枝）。

        In LangGraph 1.x, state is already a SearchState instance.
        LangGraph 1.x 中，state 直接是 SearchState 实例。
        """
        updated = await self._orchestrator.verify_and_prune(state)

        logger.debug(
            "verify_and_score node done / 验证节点完成: depth=%d branches=%d answer=%s",
            updated.current_depth,
            len(updated.active_branches),
            "set" if updated.final_answer else "not set",
        )

        return {
            "pending_candidates": updated.pending_candidates,  # Will be [] / 已清空
            "active_branches": updated.active_branches,
            "current_depth": updated.current_depth,
            "final_answer": updated.final_answer,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Router / 路由函数
    # ─────────────────────────────────────────────────────────────────────────

    def _routing(self, state: SearchState) -> Literal["continue", "end"]:
        """
        Decide whether to run another Generate+Verify round or terminate.
        决定是继续下一轮 Generate+Verify，还是终止搜索。

        Termination conditions (→ "end") / 终止条件（→ "end"）：
          1. final_answer is set — verify_and_prune() set it when depth ≥ max_depth
             final_answer 已设置，说明搜索已完成（达到最大深度或所有分支被剪枝）
        Continue condition (→ "continue") / 继续条件（→ "continue"）：
          1. final_answer is None — still exploring
             final_answer 为 None——仍在搜索中
        """
        # In LangGraph 1.x, state is a SearchState instance — access attribute directly
        # LangGraph 1.x 传来的是 SearchState 实例，直接访问属性
        final = state.final_answer if isinstance(state, SearchState) else state.get("final_answer")
        if final is not None:
            logger.debug("Router → end / 路由 → 结束")
            return "end"
        logger.debug("Router → continue / 路由 → 继续")
        return "continue"

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface / 公共接口
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def app(self):
        """Return the compiled LangGraph app for use by gateway/main.py.
        返回编译好的 LangGraph 应用，供 gateway/main.py 调用。"""
        return self._graph
