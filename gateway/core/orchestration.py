"""
BV-ToT Reasoning Orchestrator / BV-ToT 推理编排器

This module implements the two phases of the Meta-Planner:
本模块实现 Meta-Planner 的两个阶段：

  Phase 1 — generate_candidates():
    For every active branch, call RunInference num_candidates times.
    对每条活跃分支，调用 RunInference 生成 num_candidates 个候选答案。
    Output: fills state.pending_candidates
    输出：填充 state.pending_candidates（待验证的候选答案列表）

  Phase 2 — verify_and_prune():
    For every pending candidate, run three verifiers (Vv, Vt, Vl).
    对每个待验证的候选，运行三个验证器（Vv、Vt、Vl）。
    Score each candidate, discard those below threshold, keep top beam_size.
    给每个候选打分，丢弃低于阈值的，保留分数最高的 beam_size 条。
    Output: updates state.active_branches and state.current_depth
    输出：更新 state.active_branches 和 state.current_depth

Why split into two phases? / 为什么拆成两个阶段？
  The design doc requires a Meta-Planner with explicit Generate and
  VerifyAndScore nodes in the LangGraph graph. This separation makes the
  "forced external supervision" architecture explicit and observable:
  you can see Generate and VerifyAndScore as distinct spans in Jaeger.
  设计文档要求 Meta-Planner 在 LangGraph 图中有独立的 Generate 和
  VerifyAndScore 节点。这种分离让"强制外部监督"架构变得清晰可见：
  在 Jaeger 里可以看到 Generate 和 VerifyAndScore 作为独立的 span。
"""
import hashlib
import logging
import time
from types import SimpleNamespace
from typing import List, Optional

import mlflow
from opentelemetry import trace

from common.config import settings
from common.metrics import (
    GENERATE_LATENCY,
    VERIFY_LATENCY,
    CACHE_HITS,
    CACHE_MISSES,
    STEP_LATENCY,
    ACTIVE_BRANCHES,
    PRUNED_BRANCHES,
)
from common.schemas import CandidateItem, SearchState, ThoughtStep
from gateway.adapters.grpc_client import GPUClusterClient
from gateway.adapters.ray_client import get_worker_client
from gateway.adapters.pii_scrubber import scrub_dict
from gateway.adapters.redis_store import RedisStore

logger = logging.getLogger(__name__)

# Tracer for L2/L3 spans — initialized after setup_tracing() runs in main.py
# L2/L3 层 span 的追踪器——在 main.py 的 setup_tracing() 运行后自动拿到配置好的 provider
_tracer = trace.get_tracer(__name__)


class BVToTOrchestrator:
    """
    Core orchestrator implementing the BV-ToT Meta-Planner logic.
    实现 BV-ToT Meta-Planner 核心逻辑的编排器。

    Hyperparameters / 超参数:
      max_depth      — how many reasoning layers to explore / 最多探索几层推理
      beam_size      — how many branches survive each pruning / 每轮剪枝后保留几条分支
      threshold      — minimum score to keep a candidate / 候选答案的最低保留分数
      num_candidates — how many candidates to generate per branch / 每条分支生成几个候选
      alpha/beta/delta — weights for Vv / Vt / Vl in the score formula
                        Vv / Vt / Vl 在评分公式中的权重
    """

    def __init__(self) -> None:
        # gRPC client for communicating with the GPU worker
        # 用于和 GPU worker 通信的 gRPC 客户端
        self._gpu_client = get_worker_client()
        # Redis cache to avoid repeated GPU calls for the same (image, hypothesis)
        # Redis 缓存：避免对同一 (图片, 假设) 组合重复调用 GPU
        self._cache = RedisStore()

        # ── Search hyperparameters / 搜索超参数 ──────────────────────────────
        self.max_depth = 3       # Maximum tree depth / 思维树最大深度
        self.beam_size = 2       # Branches kept per round / 每轮保留的分支数
        self.threshold = 0.35    # Minimum combined score / 最低综合分数阈值
        self.num_candidates = 3  # Candidates generated per branch / 每分支生成的候选数

        # ── Verifier weights in score formula / 评分公式中各验证器的权重 ──────
        # score = alpha * Vv.confidence + beta * Vt.confidence + delta * Vl.confidence
        self.alpha = 0.3   # Vv: visual hypothesis check / 视觉假设验证权重
        self.beta = 0.3    # Vt: text-vision entity coverage / 文本视觉覆盖验证权重
        self.gamma = 0.2   # Reserved for logP (generation probability) / 预留：生成概率 logP
        self.delta = 0.2   # Vl: logical consistency check / 逻辑一致性验证权重

        # Configure MLflow to send experiment data to our tracking server
        # 配置 MLflow 把实验数据发送到追踪服务器
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT)

    # ─────────────────────────────────────────────────────────────────────────
    # Utility / 工具方法
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _md5(text: str) -> str:
        """Compress arbitrary-length text to a 32-char hash for Redis keys.
        把任意长度的文本压缩成 32 位哈希，用作 Redis 缓存 key 的一部分。"""
        return hashlib.md5(text.encode()).hexdigest()

    def _build_prompt(self, question: str, branch: List[ThoughtStep]) -> str:
        """
        Assemble the full LLaVA prompt from the question and current reasoning chain.
        把问题和当前推理链拼接成完整的 LLaVA 格式提示词。

        Format follows LLaVA's conversation template: USER: <image> ... ASSISTANT:
        格式遵循 LLaVA 的对话模板：USER: <image> ... ASSISTANT:
        The <image> token is a placeholder that LLaVA replaces with visual features.
        <image> 是占位符，LLaVA 推理时会把图像特征插入到这个位置。
        """
        reasoning = "\n".join([f"{i + 1}. {s.content}" for i, s in enumerate(branch)])
        return (
            "USER: <image>\n"
            f"Question: {question}\n\n"
            f"Current reason: {reasoning}\n\n"
            "Based on the image and current reason, provide one clear reasoning step.\n"
            "ASSISTANT: "
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Cached verifier calls / 带缓存的验证器调用
    # ─────────────────────────────────────────────────────────────────────────

    async def _cached_verify_visual(self, image_id: str, hypothesis: str) -> Optional[SimpleNamespace]:
        """
        Vv — Visual verifier with Redis caching.
        Vv 视觉验证器（带 Redis 缓存）。

        Cache key: "vv:{image_id}:{md5(hypothesis)}"
        Same image + same hypothesis → cache hit on subsequent calls.
        相同图片 + 相同假设 → 第二次调用命中缓存，无需 GPU 计算。
        """
        key = f"vv:{image_id}:{self._md5(hypothesis)}"
        cached = await self._cache.get_json(key)
        if cached:
            CACHE_HITS.labels(verifier="visual").inc()
            logger.debug("Cache HIT [Vv] / 缓存命中 key=%s", key)
            return SimpleNamespace(**cached)

        CACHE_MISSES.labels(verifier="visual").inc()
        with _tracer.start_as_current_span("verify.visual") as span:
            span.set_attribute("image_id", image_id)
            t0 = time.perf_counter()
            result = await self._gpu_client.verify_visual(image_id=image_id, hypothesis=hypothesis)
            VERIFY_LATENCY.labels(verifier="visual").observe(time.perf_counter() - t0)

        # Scrub PII from feedback BEFORE writing to Redis — design doc requirement
        # 写入 Redis 前先对 feedback 脱敏——设计文档明确要求
        if result:
            await self._cache.set_json(key, scrub_dict(
                {"is_valid": result.is_valid, "confidence": result.confidence, "feedback": result.feedback},
                fields=["feedback"],
            ))
        return result

    async def _cached_verify_textvisioncoverage(self, image_id: str, text: str) -> Optional[SimpleNamespace]:
        """
        Vt — Text-vision coverage verifier with Redis caching.
        Vt 文本视觉覆盖验证器（带 Redis 缓存）。

        Cache key: "vt:{image_id}:{md5(text)}"
        """
        key = f"vt:{image_id}:{self._md5(text)}"
        cached = await self._cache.get_json(key)
        if cached:
            CACHE_HITS.labels(verifier="textvision").inc()
            logger.debug("Cache HIT [Vt] / 缓存命中 key=%s", key)
            return SimpleNamespace(**cached)

        CACHE_MISSES.labels(verifier="textvision").inc()
        with _tracer.start_as_current_span("verify.textvision") as span:
            span.set_attribute("image_id", image_id)
            t0 = time.perf_counter()
            result = await self._gpu_client.verify_textvisioncoverage(image_id=image_id, text=text)
            VERIFY_LATENCY.labels(verifier="textvision").observe(time.perf_counter() - t0)

        # PII scrub before caching / 写入缓存前脱敏
        if result:
            await self._cache.set_json(key, scrub_dict(
                {"is_valid": result.is_valid, "confidence": result.confidence, "feedback": result.feedback},
                fields=["feedback"],
            ))
        return result

    async def _cached_verify_logical_consistency(self, history: str, hypothesis: str) -> Optional[SimpleNamespace]:
        """
        Vl — Logical consistency verifier with Redis caching.
        Vl 逻辑一致性验证器（带 Redis 缓存）。

        Cache key: "vl:{md5(history)}:{md5(hypothesis)}"
        Both sides are hashed because history text can be very long.
        两边都用 MD5 压缩，因为 history 文本可能很长。
        """
        key = f"vl:{self._md5(history)}:{self._md5(hypothesis)}"
        cached = await self._cache.get_json(key)
        if cached:
            CACHE_HITS.labels(verifier="logical").inc()
            logger.debug("Cache HIT [Vl] / 缓存命中 key=%s", key)
            return SimpleNamespace(**cached)

        CACHE_MISSES.labels(verifier="logical").inc()
        with _tracer.start_as_current_span("verify.logical") as span:
            span.set_attribute("hypothesis_preview", hypothesis[:100])
            t0 = time.perf_counter()
            result = await self._gpu_client.verify_logical_consistency(history=history, hypothesis=hypothesis)
            VERIFY_LATENCY.labels(verifier="logical").observe(time.perf_counter() - t0)

        # PII scrub before caching / 写入缓存前脱敏
        if result:
            await self._cache.set_json(key, scrub_dict(
                {"is_consistent": result.is_consistent, "confidence": result.confidence, "reason": result.reason},
                fields=["reason"],
            ))
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1: Generate / 阶段一：生成
    # ─────────────────────────────────────────────────────────────────────────

    async def generate_candidates(self, state: SearchState) -> SearchState:
        """
        Generate Phase — called by the 'generate' LangGraph node.
        生成阶段——由 LangGraph 的 'generate' 节点调用。

        For every active branch, generates num_candidates answers via RunInference.
        Stores all results in state.pending_candidates for the next verify phase.
        对每条活跃分支，调用 RunInference 生成 num_candidates 个候选答案。
        把所有结果存入 state.pending_candidates，留给下一阶段验证。
        """
        # Bootstrap: if no branches exist yet, start from an empty root
        # 初始化：如果还没有分支，用一条空路径作为起点
        if not state.active_branches:
            state.active_branches = [[]]

        candidates: List[CandidateItem] = []

        with _tracer.start_as_current_span("generate.phase") as span:
            span.set_attribute("depth", state.current_depth)
            span.set_attribute("branch_count", len(state.active_branches))

            for branch in state.active_branches:
                prompt = self._build_prompt(state.question, branch)

                for _ in range(self.num_candidates):
                    # L3 span — one span per individual Generate call
                    # L3 span：每次 Generate 调用单独一个 span
                    with _tracer.start_as_current_span("generate.call") as gen_span:
                        gen_span.set_attribute("depth", state.current_depth)
                        t0 = time.perf_counter()
                        resp = await self._gpu_client.inference(
                            image_id=state.image_id, prompt=prompt
                        )
                        GENERATE_LATENCY.observe(time.perf_counter() - t0)

                    # Clean up model output format / 清理模型输出格式
                    answer = resp.text.strip()
                    if "ASSISTANT:" in answer:
                        answer = answer.split("ASSISTANT:")[-1].strip()

                    candidates.append(CandidateItem(branch=branch, answer=answer))

        state.pending_candidates = candidates
        logger.info(
            "Generate phase done / 生成阶段完成: depth=%d branches=%d candidates=%d",
            state.current_depth, len(state.active_branches), len(candidates),
        )
        return state

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 2: Verify & Prune / 阶段二：验证与剪枝
    # ─────────────────────────────────────────────────────────────────────────

    async def verify_and_prune(self, state: SearchState) -> SearchState:
        """
        Verify & Prune Phase — called by the 'verify_and_score' LangGraph node.
        验证与剪枝阶段——由 LangGraph 的 'verify_and_score' 节点调用。

        For each pending candidate:
          1. Run Vv, Vt, Vl verifiers (with Redis caching)
          2. Compute score = alpha*Vv + beta*Vt + delta*Vl
          3. Discard if score < threshold
        Then keep only the top beam_size branches.
        对每个待验证候选：
          1. 运行 Vv、Vt、Vl 验证器（带 Redis 缓存）
          2. 计算 score = alpha*Vv + beta*Vt + delta*Vl
          3. 分数低于阈值直接丢弃
        然后只保留分数最高的 beam_size 条分支。
        """
        total_candidates = len(state.pending_candidates)
        new_branches: List[List[ThoughtStep]] = []

        # L2 span — covers the entire verify+prune round for this depth level
        # L2 span：覆盖当前深度层的完整验证+剪枝过程
        with _tracer.start_as_current_span("verify_and_score.phase") as span:
            span.set_attribute("depth", state.current_depth)
            span.set_attribute("candidate_count", total_candidates)
            step_start = time.perf_counter()

            for item in state.pending_candidates:
                # Reconstruct reasoning history for logical consistency check
                # 重建推理历史，供逻辑一致性验证器使用
                reasoning = "\n".join(
                    [f"{i + 1}. {s.content}" for i, s in enumerate(item.branch)]
                )

                # Run all three verifiers — results may come from Redis cache
                # 运行三个验证器——结果可能直接来自 Redis 缓存
                vv = await self._cached_verify_visual(
                    image_id=state.image_id, hypothesis=item.answer
                )
                vt = await self._cached_verify_textvisioncoverage(
                    image_id=state.image_id, text=item.answer
                )
                vl = await self._cached_verify_logical_consistency(
                    history=reasoning, hypothesis=item.answer
                )

                # If any verifier fails (RPC error), discard this candidate
                # 任意一个验证器调用失败（RPC 错误），丢弃这个候选
                if not vv or not vt or not vl:
                    continue

                # Weighted score formula (gamma/logP reserved for future use)
                # 加权评分公式（gamma/logP 预留，暂未接入）
                score = (
                    self.alpha * vv.confidence
                    + self.beta * vt.confidence
                    + self.delta * vl.confidence
                )

                if score >= self.threshold:
                    step = ThoughtStep(
                        step_index=state.current_depth + 1,
                        content=item.answer,
                        score=score,
                    )
                    new_branches.append(item.branch + [step])

            # ── Prune: keep top beam_size branches / 剪枝：保留分数最高的 beam_size 条 ──
            if new_branches:
                new_branches.sort(key=lambda x: x[-1].score, reverse=True)
                pruned_count = max(0, len(new_branches) - self.beam_size)
                state.active_branches = new_branches[: self.beam_size]
            else:
                pruned_count = total_candidates  # All candidates failed / 所有候选都未通过
                state.active_branches = []

            # Clear pending candidates — they've been processed
            # 清空待验证候选列表，已经处理完毕
            state.pending_candidates = []

            # ── Update Prometheus metrics / 更新 Prometheus 指标 ──────────────
            ACTIVE_BRANCHES.set(len(state.active_branches))
            PRUNED_BRANCHES.inc(pruned_count)
            STEP_LATENCY.labels(depth=str(state.current_depth)).observe(
                time.perf_counter() - step_start
            )

            logger.info(
                "Verify phase done / 验证阶段完成: depth=%d candidates=%d kept=%d pruned=%d",
                state.current_depth, total_candidates,
                len(state.active_branches), pruned_count,
            )

        # Advance to the next depth level / 推进到下一层
        state.current_depth += 1

        # ── Determine final answer if search is complete / 搜索完成时确定最终答案 ──
        if state.current_depth >= state.max_depth or not state.active_branches:
            if state.active_branches:
                best = max(state.active_branches, key=lambda x: x[-1].score)
                state.final_answer = best[-1].content
                best_score = best[-1].score
            else:
                state.final_answer = "No valid reasoning path found."
                best_score = 0.0

            logger.info(
                "Search complete / 搜索完成: depth=%d answer=%.80s",
                state.current_depth, state.final_answer,
            )

            # Log this reasoning run to MLflow for experiment tracking
            # 把这次推理结果记录到 MLflow，用于实验追踪和模型版本比较
            try:
                with mlflow.start_run(run_name=state.trace_id):
                    mlflow.log_param("image_id", state.image_id)
                    mlflow.log_param("question", state.question[:200])
                    mlflow.log_param("max_depth", state.max_depth)
                    mlflow.log_param("beam_size", self.beam_size)
                    mlflow.log_param("num_candidates", self.num_candidates)
                    mlflow.log_param("threshold", self.threshold)
                    mlflow.log_metric("best_score", best_score)
                    mlflow.log_metric("final_depth", state.current_depth)
                    mlflow.log_metric("active_branches", len(state.active_branches))
                    mlflow.log_text(state.final_answer or "", "final_answer.txt")
            except Exception as exc:
                # MLflow failure must never crash the main reasoning flow
                # MLflow 失败绝不能影响主推理流程
                logger.warning(
                    "MLflow logging failed (non-fatal) / MLflow 记录失败（不影响推理）: %s", exc
                )

        return state
