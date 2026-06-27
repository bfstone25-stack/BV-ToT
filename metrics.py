"""
BV-ToT Paper Metrics — MLflow integration and evaluation helpers.

Implements the three paper metrics (Table 1–3):
  - Ans-Acc:      answer accuracy (%)
  - Consis@I:     image-text consistency (%)
  - Logic-Consis: logical contradiction rate (%, lower is better)
  
Also tracks latency per solve call.
Paper reference: Sec 5, Tables 1-5.
"""

import time
import logging
from typing import List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger("bv_tot.metrics")

try:
    import mlflow
    _MLFLOW = True
except ImportError:
    _MLFLOW = False

@dataclass
class BVToTMetrics:
    """Accumulates metrics over an eval set."""
    total: int = 0
    correct: int = 0
    consistent: int = 0
    logic_errors: int = 0
    latencies_ms: List[float] = field(default_factory=list)

    def update(self, is_correct: bool, is_consistent: bool, has_logic_error: bool, latency_ms: float):
        self.total += 1
        if is_correct:    self.correct += 1
        if is_consistent: self.consistent += 1
        if has_logic_error: self.logic_errors += 1
        self.latencies_ms.append(latency_ms)

    @property
    def ans_acc(self) -> float:
        return 100.0 * self.correct / self.total if self.total else 0.0

    @property
    def consis_at_I(self) -> float:
        return 100.0 * self.consistent / self.total if self.total else 0.0

    @property
    def logic_consis_err(self) -> float:
        return 100.0 * self.logic_errors / self.total if self.total else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0

    def log_to_mlflow(self, step: Optional[int] = None, prefix: str = "eval"):
        if not _MLFLOW:
            logger.warning("MLflow not installed; skipping metric log.")
            return
        d = {
            f"{prefix}/ans_acc":          self.ans_acc,
            f"{prefix}/consis_at_I":      self.consis_at_I,
            f"{prefix}/logic_consis_err": self.logic_consis_err,
            f"{prefix}/avg_latency_ms":   self.avg_latency_ms,
            f"{prefix}/total_samples":    float(self.total),
        }
        mlflow.log_metrics(d, step=step)
        logger.info(f"[MLflow] {d}")

    def __repr__(self):
        return (
            f"BVToTMetrics(n={self.total} | "
            f"Ans-Acc={self.ans_acc:.1f}% | "
            f"Consis@I={self.consis_at_I:.1f}% | "
            f"LogicErr={self.logic_consis_err:.1f}% | "
            f"Lat={self.avg_latency_ms:.0f}ms)"
        )


def adaptive_threshold(depth: int, max_depth: int, tau_0: float = 0.5, tau_T: float = 0.7) -> float:
    """
    Ramping threshold schedule from paper Sec 3.4:
      τ(t) = τ_0 + (τ_T − τ_0) * min(1, t / (T_max − 1))
    Starts permissive at early depths, tightens as reasoning deepens.
    """
    if max_depth <= 1:
        return tau_T
    return tau_0 + (tau_T - tau_0) * min(1.0, depth / max(1, max_depth - 1))


def exponential_inconsistency_bound(depth: int, p_verifier_miss: float = 0.15) -> float:
    """
    Theorem 1 (paper Sec 4): P(accepting inconsistent path at depth t) ≤ p^t
    where p = probability a single verifier misses an error.
    Returns the upper bound at given depth.
    """
    return p_verifier_miss ** depth


def unified_score(v_visual: float, v_coverage: float, lm_prior: float, v_logic: float,
                  alpha: float = 0.35, beta: float = 0.25,
                  gamma: float = 0.20, delta: float = 0.20) -> float:
    """
    BV-ToT unified branch score (paper Eq. 3):
      S(b) = α·Vv + β·Vt + γ·P_lm + δ·Vl
    Weights sum to 1.0 (α+β+γ+δ = 1.0).
    """
    return alpha * v_visual + beta * v_coverage + gamma * lm_prior + delta * v_logic
