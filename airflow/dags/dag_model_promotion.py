"""
DAG 3: 模型晋升决策流水线 / Model Promotion Pipeline
======================================================

职责 / Responsibility:
    比较 MLflow 里当前"冠军"模型和最新"挑战者"模型的指标，
    如果挑战者更好，自动将其提升为新的冠军并更新标签。

    Compare current "champion" and latest "challenger" model metrics in MLflow.
    If the challenger is better, automatically promote it as the new champion.

调度 / Schedule:
    由 dag_model_eval 通过 TriggerDagRunOperator 触发（不单独定时调度）
    Triggered by dag_model_eval via TriggerDagRunOperator (no independent schedule)

晋升判定逻辑 / Promotion logic:
    challenger.eval_avg_best_score > champion.eval_avg_best_score + PROMOTION_THRESHOLD
    且 challenger.eval_success_rate >= MINIMUM_SUCCESS_RATE
    And challenger.eval_success_rate >= MINIMUM_SUCCESS_RATE

结果记录 / Outcome recording:
    无论晋升与否，都在 MLflow 的 "bvtot-promotion" 实验里记录一条 run，
    方便审计和回溯所有历史决策。
    Either way, a run is logged to the "bvtot-promotion" MLflow experiment
    for full audit trail.

任务流 / Task flow:
    load_champion_and_challenger
              ↓
         decide_promotion  ←── BranchPythonOperator
          ↙           ↘
  promote_model    reject_challenger
          ↘           ↙
           log_decision
"""

import json
import logging
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

logger = logging.getLogger(__name__)

# ── 配置 / Configuration ──────────────────────────────────────────────────────
_MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

# 晋升门槛：挑战者的 eval_avg_best_score 必须比冠军高这么多才能晋升
# Promotion threshold: challenger must beat champion by at least this delta
_PROMOTION_THRESHOLD = float(os.getenv("BVTOT_PROMOTION_THRESHOLD", "0.02"))

# 最低成功率：如果挑战者推理成功率低于这个值，无论分数多高都不晋升
# Min success rate: challenger must achieve this inference success rate to qualify
_MINIMUM_SUCCESS_RATE = float(os.getenv("BVTOT_MIN_SUCCESS_RATE", "0.7"))

_DEFAULT_ARGS = {
    "owner":          "bvtot-team",
    "depends_on_past": False,
    "retries":         1,
    "retry_delay":     timedelta(minutes=5),
    "email_on_failure": False,
}


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: 加载冠军和挑战者的指标 / Load champion and challenger metrics
# ─────────────────────────────────────────────────────────────────────────────

def load_champion_and_challenger(**context) -> None:
    """
    从 MLflow 查询：
    1. 当前冠军：tag model_role="champion" 的最新 eval run
    2. 最新挑战者：tag model_role="challenger" 且未被评估的最新 run

    Query MLflow for:
    1. Current champion: latest eval run tagged model_role="champion"
    2. Latest challenger: latest eval run tagged model_role="challenger"

    如果找不到冠军（首次运行），直接把挑战者提升为冠军。
    If no champion exists (first run), promote challenger automatically.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(_MLFLOW_URI)
    client = MlflowClient(_MLFLOW_URI)

    exp = client.get_experiment_by_name("bvtot-eval")
    if not exp:
        logger.warning("No bvtot-eval experiment found. Nothing to compare.")
        context["ti"].xcom_push(key="skip_reason", value="no_eval_experiment")
        return

    exp_id = exp.experiment_id

    # ── 找冠军 / Find champion ────────────────────────────────────────────────
    champion_runs = client.search_runs(
        experiment_ids=[exp_id],
        filter_string='tags.model_role = "champion"',
        order_by=["start_time DESC"],
        max_results=1,
    )
    champion = champion_runs[0] if champion_runs else None

    # ── 找最新挑战者 / Find latest challenger ─────────────────────────────────
    challenger_runs = client.search_runs(
        experiment_ids=[exp_id],
        filter_string='tags.model_role = "challenger"',
        order_by=["start_time DESC"],
        max_results=1,
    )

    if not challenger_runs:
        logger.warning("No challenger run found in bvtot-eval — nothing to compare.")
        context["ti"].xcom_push(key="skip_reason", value="no_challenger")
        return

    challenger = challenger_runs[0]

    # ── 序列化指标传递给下游 / Serialize metrics for downstream tasks ──────────
    def _extract_metrics(run):
        if run is None:
            return None
        return {
            "run_id":               run.info.run_id,
            "eval_avg_best_score":  run.data.metrics.get("eval_avg_best_score", 0.0),
            "eval_success_rate":    run.data.metrics.get("eval_success_rate", 0.0),
            "eval_avg_latency_s":   run.data.metrics.get("eval_avg_latency_s", 0.0),
            "eval_keyword_coverage": run.data.metrics.get("eval_keyword_coverage", 0.0),
            "eval_sample_count":    run.data.metrics.get("eval_sample_count", 0),
            "eval_date":            run.data.params.get("eval_date", "unknown"),
        }

    champion_metrics   = _extract_metrics(champion)
    challenger_metrics = _extract_metrics(challenger)

    logger.info("Champion metrics:   %s", champion_metrics)
    logger.info("Challenger metrics: %s", challenger_metrics)

    context["ti"].xcom_push(key="champion_metrics",   value=json.dumps(champion_metrics))
    context["ti"].xcom_push(key="challenger_metrics", value=json.dumps(challenger_metrics))


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: 晋升决策（分支节点）/ Promotion decision (branch operator)
# ─────────────────────────────────────────────────────────────────────────────

def decide_promotion(**context) -> str:
    """
    决定走"晋升"还是"拒绝"分支。
    Decide between the "promote" or "reject" branch.

    晋升条件 / Promotion conditions:
    1. 挑战者分数 > 冠军分数 + PROMOTION_THRESHOLD
       Challenger score > champion score + PROMOTION_THRESHOLD
    2. 挑战者成功率 >= MINIMUM_SUCCESS_RATE
       Challenger success rate >= MINIMUM_SUCCESS_RATE
    3. 如果当前没有冠军（首次运行），自动晋升
       If no champion yet (first run), auto-promote

    Returns: "promote_model" | "reject_challenger"
    """
    # 检查是否有跳过信号 / Check for skip signals from upstream
    skip_reason = context["ti"].xcom_pull(key="skip_reason", task_ids="load_champion_and_challenger")
    if skip_reason:
        logger.info("Skipping decision due to: %s", skip_reason)
        return "reject_challenger"

    champion_raw   = context["ti"].xcom_pull(key="champion_metrics",   task_ids="load_champion_and_challenger")
    challenger_raw = context["ti"].xcom_pull(key="challenger_metrics", task_ids="load_champion_and_challenger")

    if not challenger_raw:
        logger.warning("No challenger metrics available — rejecting.")
        return "reject_challenger"

    challenger = json.loads(challenger_raw)
    champion   = json.loads(champion_raw) if champion_raw else None

    chall_score   = challenger.get("eval_avg_best_score", 0.0)
    chall_success = challenger.get("eval_success_rate", 0.0)

    # 成功率门槛检查 / Success rate gate
    if chall_success < _MINIMUM_SUCCESS_RATE:
        logger.info(
            "Challenger rejected: success_rate=%.3f < threshold=%.3f",
            chall_success, _MINIMUM_SUCCESS_RATE,
        )
        context["ti"].xcom_push(key="rejection_reason",
                                 value=f"success_rate {chall_success:.3f} < {_MINIMUM_SUCCESS_RATE}")
        return "reject_challenger"

    # 首次运行：无冠军 → 自动晋升 / First run: no champion → auto-promote
    if champion is None:
        logger.info("No champion exists yet — auto-promoting challenger (score=%.4f).", chall_score)
        return "promote_model"

    champ_score = champion.get("eval_avg_best_score", 0.0)
    delta       = chall_score - champ_score

    logger.info(
        "Score comparison: challenger=%.4f  champion=%.4f  delta=%.4f  threshold=%.4f",
        chall_score, champ_score, delta, _PROMOTION_THRESHOLD,
    )

    if delta >= _PROMOTION_THRESHOLD:
        logger.info("Challenger PROMOTED: score delta %.4f >= threshold %.4f", delta, _PROMOTION_THRESHOLD)
        context["ti"].xcom_push(key="promotion_delta", value=delta)
        return "promote_model"
    else:
        logger.info("Challenger rejected: delta %.4f < threshold %.4f", delta, _PROMOTION_THRESHOLD)
        context["ti"].xcom_push(key="rejection_reason",
                                 value=f"delta {delta:.4f} < threshold {_PROMOTION_THRESHOLD}")
        return "reject_challenger"


# ─────────────────────────────────────────────────────────────────────────────
# Task 3a: 晋升冠军 / Promote challenger to champion
# ─────────────────────────────────────────────────────────────────────────────

def promote_model(**context) -> None:
    """
    执行晋升操作：
    1. 给新冠军 run 打上 model_role="champion" 标签
    2. 把旧冠军的标签改为 model_role="retired"
    3. 在 "bvtot-promotion" 实验里记录晋升事件

    Execute promotion:
    1. Tag the new champion run with model_role="champion"
    2. Update old champion's tag to model_role="retired"
    3. Log the promotion event to the "bvtot-promotion" MLflow experiment
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(_MLFLOW_URI)
    client = MlflowClient(_MLFLOW_URI)

    challenger_raw = context["ti"].xcom_pull(key="challenger_metrics", task_ids="load_champion_and_challenger")
    champion_raw   = context["ti"].xcom_pull(key="champion_metrics",   task_ids="load_champion_and_challenger")
    challenger     = json.loads(challenger_raw)
    champion       = json.loads(champion_raw) if champion_raw else None

    new_champion_run_id = challenger["run_id"]
    delta = context["ti"].xcom_pull(key="promotion_delta", task_ids="decide_promotion") or 0.0

    # 把新冠军的标签从 "challenger" 改为 "champion"
    # Retag new champion from "challenger" → "champion"
    client.set_tag(new_champion_run_id, "model_role",        "champion")
    client.set_tag(new_champion_run_id, "promoted_at",       datetime.utcnow().isoformat())
    client.set_tag(new_champion_run_id, "promotion_delta",   f"{delta:.4f}")
    logger.info("Tagged run %s as new champion.", new_champion_run_id[:8])

    # 把旧冠军标记为 "retired" / Mark old champion as "retired"
    if champion:
        old_champion_run_id = champion["run_id"]
        client.set_tag(old_champion_run_id, "model_role",   "retired")
        client.set_tag(old_champion_run_id, "retired_at",   datetime.utcnow().isoformat())
        logger.info("Retired old champion run %s.", old_champion_run_id[:8])

    # ── 在 promotion 实验里记录决策 / Log promotion decision ─────────────────
    mlflow.set_experiment("bvtot-promotion")
    with mlflow.start_run(run_name=f"promote_{context['ds'].replace('-', '')}"):
        mlflow.set_tag("decision",         "promoted")
        mlflow.set_tag("new_champion_run", new_champion_run_id)
        mlflow.set_tag("old_champion_run", champion["run_id"] if champion else "none")
        mlflow.log_metric("promotion_score_delta", delta)
        mlflow.log_metric("new_champion_score",    challenger.get("eval_avg_best_score", 0.0))
        mlflow.log_metric("old_champion_score",    champion.get("eval_avg_best_score", 0.0) if champion else 0.0)

    logger.info(
        "PROMOTION COMPLETE: new champion score=%.4f (delta=+%.4f vs old champion).",
        challenger.get("eval_avg_best_score", 0.0), delta,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Task 3b: 拒绝挑战者 / Reject challenger
# ─────────────────────────────────────────────────────────────────────────────

def reject_challenger(**context) -> None:
    """
    拒绝挑战者：打上 model_role="rejected" 标签，记录拒绝原因。
    Reject challenger: tag with model_role="rejected", log rejection reason.

    这条审计记录很有价值：帮助团队了解为什么模型没有被晋升。
    This audit record is valuable: helps the team understand why the model wasn't promoted.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(_MLFLOW_URI)
    client = MlflowClient(_MLFLOW_URI)

    challenger_raw = context["ti"].xcom_pull(key="challenger_metrics", task_ids="load_champion_and_challenger")
    rejection_reason = context["ti"].xcom_pull(key="rejection_reason", task_ids="decide_promotion") or "score_below_threshold"

    if challenger_raw:
        challenger = json.loads(challenger_raw)
        client.set_tag(challenger["run_id"], "model_role",        "rejected")
        client.set_tag(challenger["run_id"], "rejection_reason",  rejection_reason)
        client.set_tag(challenger["run_id"], "rejected_at",       datetime.utcnow().isoformat())
        logger.info("Challenger run %s tagged as rejected (reason: %s).",
                    challenger["run_id"][:8], rejection_reason)

    # 在 promotion 实验里也记录拒绝事件 / Log rejection event to promotion experiment
    mlflow.set_experiment("bvtot-promotion")
    with mlflow.start_run(run_name=f"reject_{context['ds'].replace('-', '')}"):
        mlflow.set_tag("decision",         "rejected")
        mlflow.set_tag("rejection_reason", rejection_reason)
        if challenger_raw:
            challenger = json.loads(challenger_raw)
            mlflow.log_metric("challenger_score",
                              challenger.get("eval_avg_best_score", 0.0))

    logger.info("Challenger rejected. Champion remains unchanged. Reason: %s", rejection_reason)


# ─────────────────────────────────────────────────────────────────────────────
# DAG 定义 / DAG definition
# ─────────────────────────────────────────────────────────────────────────────

with DAG(
    dag_id="bvtot_model_promotion",
    description=(
        "比较 Champion vs Challenger，自动晋升或拒绝。"
        " / Compare Champion vs Challenger; auto-promote or reject."
    ),
    schedule_interval=None,   # 仅由 dag_model_eval 触发，不自动调度
    start_date=datetime(2026, 1, 1),   # Triggered externally — no independent schedule
    catchup=False,
    default_args=_DEFAULT_ARGS,
    tags=["bvtot", "promotion", "mlflow"],
) as dag:

    load_task = PythonOperator(
        task_id="load_champion_and_challenger",
        python_callable=load_champion_and_challenger,
    )

    # BranchPythonOperator：根据函数返回值决定走哪条分支
    # BranchPythonOperator: routes to the branch matching the returned task_id
    decide_task = BranchPythonOperator(
        task_id="decide_promotion",
        python_callable=decide_promotion,
    )

    promote_task = PythonOperator(
        task_id="promote_model",
        python_callable=promote_model,
    )

    reject_task = PythonOperator(
        task_id="reject_challenger",
        python_callable=reject_challenger,
    )

    # 两个分支都汇聚到这里，用 trigger_rule="none_failed_min_one_success"
    # Both branches converge here using trigger_rule to allow either path
    end_task = EmptyOperator(
        task_id="log_decision",
        trigger_rule="none_failed_min_one_success",
    )

    # ── 任务顺序 / Task order ──────────────────────────────────────────────
    #
    #   load_champion_and_challenger
    #              ↓
    #        decide_promotion
    #         ↙           ↘
    #   promote_model   reject_challenger
    #         ↘           ↙
    #          log_decision

    load_task >> decide_task >> [promote_task, reject_task] >> end_task
