"""
DAG 1: 数据 ETL 流水线 / Data ETL Pipeline
============================================

职责 / Responsibility:
    每日从 MLflow 提取推理日志，用 Spark 聚合统计，
    把结果写入 MinIO 供下游分析使用。

    Daily: pull reasoning logs from MLflow, aggregate stats with Spark,
    write summary to MinIO for downstream analysis.

调度 / Schedule: 每天凌晨 2 点 / Daily at 02:00

DAG 依赖链 / DAG chain:
    dag_data_etl  →  dag_model_eval  →  dag_model_promotion
    （本 DAG 完成后自动触发 dag_model_eval）
    (This DAG triggers dag_model_eval on completion)

任务顺序 / Task order:
    check_new_mlflow_runs
          ↓
    extract_run_metrics        validate_data_quality
          ↓                          ↓
          └──────────────────────────┘
                      ↓
            run_spark_aggregation
                      ↓
            write_summary_to_minio
                      ↓
            trigger_model_eval_dag
"""

import json
import logging
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.models import Variable

logger = logging.getLogger(__name__)

# ── DAG 默认参数 / DAG default arguments ─────────────────────────────────────
# 失败时最多重试 2 次，间隔 5 分钟，避免因网络抖动导致的误报
# Retry up to 2 times with 5-minute intervals to handle transient failures
_DEFAULT_ARGS = {
    "owner": "bvtot-team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,   # 可替换为真实邮件 / Replace with real alert
}

# ── 从环境变量读取配置 / Read config from environment variables ────────────────
# 与整个项目的配置方式保持一致，不在代码里写死任何地址
# Consistent with project-wide config approach — no hardcoded URLs
_MLFLOW_URI   = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
_S3_ENDPOINT  = os.getenv("S3_ENDPOINT", "http://minio:9000")
_S3_BUCKET    = os.getenv("S3_BUCKET", "bvtot-lake")
_S3_KEY       = os.getenv("S3_ACCESS_KEY", "")
_S3_SECRET    = os.getenv("S3_SECRET_KEY", "")
_SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")

# ETL 统计结果在 MinIO 里的存放路径 / Output path in MinIO
_ETL_OUTPUT_PREFIX = "etl-summaries"


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: 检查是否有新的 MLflow runs / Check for new MLflow runs
# ─────────────────────────────────────────────────────────────────────────────

def check_new_mlflow_runs(**context) -> str:
    """
    查询 MLflow，确认自上次 ETL 运行以来是否有新的推理记录。
    Query MLflow to confirm whether new reasoning runs exist since the last ETL.

    如果没有新数据，直接跳过后续任务（路由到 skip_etl 节点）。
    If no new data, skip downstream tasks by routing to the skip_etl branch.

    Returns: "extract_run_metrics" | "skip_etl"
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(_MLFLOW_URI)
    client = MlflowClient(_MLFLOW_URI)

    # 取"上次 ETL 时间"——如果没有记录，默认查最近 7 天
    # Get "last ETL time" — defaults to 7 days ago if no record exists
    last_etl_ts = Variable.get("bvtot_last_etl_timestamp", default_var=None)
    if last_etl_ts:
        cutoff_ms = int(float(last_etl_ts)) * 1000  # 转为毫秒时间戳 / Convert to ms
    else:
        cutoff_ms = int((datetime.utcnow() - timedelta(days=7)).timestamp()) * 1000

    exp = client.get_experiment_by_name("bvtot-reasoning")
    if not exp:
        logger.info("No bvtot-reasoning experiment found yet, skipping ETL.")
        return "skip_etl"

    # 查询 cutoff 时间之后的 runs / Query runs after cutoff time
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"attributes.start_time > {cutoff_ms}",
    )

    if not runs:
        logger.info("No new MLflow runs since last ETL (cutoff: %s). Skipping.", cutoff_ms)
        return "skip_etl"

    logger.info("Found %d new MLflow runs to process.", len(runs))
    # 把 run 数量传给下游任务 / Pass run count to downstream tasks
    context["ti"].xcom_push(key="new_run_count", value=len(runs))
    context["ti"].xcom_push(key="cutoff_ms", value=cutoff_ms)
    return "extract_run_metrics"


# ─────────────────────────────────────────────────────────────────────────────
# Task 2a: 提取 run 指标 / Extract run metrics from MLflow
# ─────────────────────────────────────────────────────────────────────────────

def extract_run_metrics(**context) -> None:
    """
    从 MLflow 拉取所有 bvtot-reasoning 实验的 run 数据，
    整理成列表供后续 Spark 聚合使用。
    Pull all bvtot-reasoning runs from MLflow and format them
    into a list for downstream Spark aggregation.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(_MLFLOW_URI)
    client = MlflowClient(_MLFLOW_URI)

    cutoff_ms = context["ti"].xcom_pull(key="cutoff_ms", task_ids="check_new_mlflow_runs")

    exp = client.get_experiment_by_name("bvtot-reasoning")
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"attributes.start_time > {cutoff_ms}",
        order_by=["start_time DESC"],
    )

    # 把 run 数据序列化为简单字典列表 / Serialize runs into a list of dicts
    records = []
    for run in runs:
        records.append({
            "run_id":       run.info.run_id,
            "start_time":   run.info.start_time,
            "image_id":     run.data.params.get("image_id", ""),
            "question":     run.data.params.get("question", "")[:100],
            "best_score":   run.data.metrics.get("best_score", 0.0),
            "final_depth":  run.data.metrics.get("final_depth", 0),
            "beam_size":    int(run.data.params.get("beam_size", 2)),
            "max_depth":    int(run.data.params.get("max_depth", 3)),
        })

    logger.info("Extracted %d run records from MLflow.", len(records))
    context["ti"].xcom_push(key="run_records", value=json.dumps(records))


# ─────────────────────────────────────────────────────────────────────────────
# Task 2b: 数据质量检查 / Data quality validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_data_quality(**context) -> None:
    """
    对提取的 run 数据做基本质量检查：
    Basic quality checks on extracted run data:
    - best_score 必须在 [0, 1] 之间 / best_score must be in [0, 1]
    - final_depth 不超过 max_depth / final_depth must not exceed max_depth
    - 检测分数异常低的 run / Flag runs with suspiciously low scores

    发现问题时记录警告，不阻塞流水线（数据质量问题不应停止 ETL）。
    Logs warnings on issues — quality failures don't block the pipeline.
    """
    raw = context["ti"].xcom_pull(key="run_records", task_ids="extract_run_metrics")
    if not raw:
        logger.warning("No run records to validate.")
        return

    records = json.loads(raw)
    issues = []

    for r in records:
        score = r.get("best_score", 0.0)
        depth = r.get("final_depth", 0)
        max_d = r.get("max_depth", 3)

        if not (0.0 <= score <= 1.0):
            issues.append(f"run {r['run_id'][:8]}: best_score={score} out of [0,1]")
        if depth > max_d:
            issues.append(f"run {r['run_id'][:8]}: final_depth={depth} > max_depth={max_d}")
        if score < 0.1 and depth > 0:
            issues.append(f"run {r['run_id'][:8]}: suspiciously low score={score:.3f}")

    if issues:
        logger.warning("Data quality issues found (%d): %s", len(issues), "; ".join(issues))
    else:
        logger.info("Data quality OK — %d records passed all checks.", len(records))

    context["ti"].xcom_push(key="quality_issues", value=issues)


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: Spark 聚合统计 / Spark aggregation
# ─────────────────────────────────────────────────────────────────────────────

def run_spark_aggregation(**context) -> None:
    """
    用 PySpark 对 MLflow run 记录做统计聚合：
    Use PySpark to aggregate statistics from MLflow run records:

    1. 按 image_id 分组 → 该图片的平均分、最高分、推理次数
       Group by image_id → avg score, max score, inference count per image
    2. 按 beam_size/max_depth 分组 → 超参数效果对比
       Group by beam_size/max_depth → hyperparameter performance comparison
    3. 全局统计 → 整体系统性能快照
       Global stats → overall system performance snapshot

    本地用 local[*] Spark，生产环境换成 YARN/K8s 集群。
    Runs locally with Spark local[*]; in production, swap for YARN/K8s.
    """
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError:
        # Spark 未安装时优雅降级到 pandas / Graceful fallback to pandas if no Spark
        logger.warning("PySpark not available — falling back to pandas aggregation.")
        _run_pandas_aggregation(context)
        return

    raw = context["ti"].xcom_pull(key="run_records", task_ids="extract_run_metrics")
    if not raw:
        logger.warning("No records to aggregate.")
        return

    records = json.loads(raw)

    spark = (
        SparkSession.builder
        .appName("BV-ToT-ETL-Aggregation")
        .master(_SPARK_MASTER)
        # S3/MinIO 连接配置 / S3/MinIO connection
        .config("spark.hadoop.fs.s3a.endpoint",          _S3_ENDPOINT)
        .config("spark.hadoop.fs.s3a.access.key",         _S3_KEY)
        .config("spark.hadoop.fs.s3a.secret.key",         _S3_SECRET)
        .config("spark.hadoop.fs.s3a.path.style.access",  "true")
        # 减少本地模式下的日志噪音 / Reduce log noise in local mode
        .config("spark.sql.adaptive.enabled",              "false")
        .config("spark.ui.showConsoleProgress",            "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    df = spark.createDataFrame(records)

    # 按图片聚合 / Per-image aggregation
    image_stats = (
        df.groupBy("image_id")
          .agg(
              F.count("run_id").alias("total_runs"),
              F.round(F.avg("best_score"), 4).alias("avg_best_score"),
              F.round(F.max("best_score"), 4).alias("max_best_score"),
              F.round(F.min("best_score"), 4).alias("min_best_score"),
              F.round(F.avg("final_depth"), 2).alias("avg_depth"),
          )
    )

    # 超参数效果对比 / Hyperparameter performance comparison
    hyperparam_stats = (
        df.groupBy("beam_size", "max_depth")
          .agg(
              F.count("run_id").alias("run_count"),
              F.round(F.avg("best_score"), 4).alias("avg_score"),
          )
          .orderBy(F.desc("avg_score"))
    )

    # 全局快照 / Global snapshot
    global_stats = df.agg(
        F.count("run_id").alias("total_runs"),
        F.round(F.avg("best_score"), 4).alias("global_avg_score"),
        F.round(F.avg("final_depth"), 2).alias("global_avg_depth"),
    ).collect()[0].asDict()

    logger.info("Global stats: %s", global_stats)

    # 把结果序列化，传给下一个写入任务 / Serialize for the MinIO write task
    summary = {
        "etl_run_at": datetime.utcnow().isoformat(),
        "records_processed": len(records),
        "global_stats": global_stats,
        "image_stats": [r.asDict() for r in image_stats.collect()],
        "hyperparam_stats": [r.asDict() for r in hyperparam_stats.collect()],
    }

    spark.stop()
    context["ti"].xcom_push(key="etl_summary", value=json.dumps(summary))
    logger.info("Spark aggregation done. %d image groups computed.", len(summary["image_stats"]))


def _run_pandas_aggregation(context) -> None:
    """
    Spark 不可用时的 pandas 降级方案。
    Pandas fallback when PySpark is not available (e.g., local Mac dev).
    """
    import pandas as pd

    raw = context["ti"].xcom_pull(key="run_records", task_ids="extract_run_metrics")
    if not raw:
        return

    records = json.loads(raw)
    df = pd.DataFrame(records)

    image_stats = (
        df.groupby("image_id")["best_score"]
          .agg(["count", "mean", "max", "min"])
          .round(4)
          .reset_index()
          .rename(columns={"count": "total_runs", "mean": "avg_best_score",
                           "max": "max_best_score", "min": "min_best_score"})
          .to_dict("records")
    )

    global_stats = {
        "total_runs": len(df),
        "global_avg_score": round(df["best_score"].mean(), 4),
        "global_avg_depth": round(df["final_depth"].mean(), 2),
    }

    summary = {
        "etl_run_at": datetime.utcnow().isoformat(),
        "records_processed": len(records),
        "global_stats": global_stats,
        "image_stats": image_stats,
        "hyperparam_stats": [],
    }

    context["ti"].xcom_push(key="etl_summary", value=json.dumps(summary))
    logger.info("Pandas aggregation done: %s", global_stats)


# ─────────────────────────────────────────────────────────────────────────────
# Task 4: 写入 MinIO / Write summary to MinIO
# ─────────────────────────────────────────────────────────────────────────────

def write_summary_to_minio(**context) -> None:
    """
    把聚合结果以 JSON 格式写入 MinIO，路径为：
    Write aggregated summary as JSON to MinIO at:
        s3://bvtot-lake/etl-summaries/YYYY-MM-DD/summary.json

    历史记录永久保留，可随时回溯任一日的聚合结果。
    Historical summaries are retained indefinitely for retrospective analysis.
    """
    import boto3
    from botocore.client import Config

    summary_raw = context["ti"].xcom_pull(key="etl_summary", task_ids="run_spark_aggregation")
    if not summary_raw:
        logger.warning("No ETL summary to write — skipping MinIO upload.")
        return

    # 用执行日期作为目录名，保证同一天重跑是幂等的（会覆盖）
    # Use execution date as directory — re-running the same day is idempotent (overwrites)
    exec_date = context["ds"]  # e.g. "2026-06-11"
    key = f"{_ETL_OUTPUT_PREFIX}/{exec_date}/summary.json"

    try:
        s3 = boto3.client(
            "s3",
            endpoint_url=_S3_ENDPOINT,
            aws_access_key_id=_S3_KEY,
            aws_secret_access_key=_S3_SECRET,
            config=Config(signature_version="s3v4"),
        )
        s3.put_object(
            Bucket=_S3_BUCKET,
            Key=key,
            Body=summary_raw.encode("utf-8"),
            ContentType="application/json",
        )
        logger.info("ETL summary written to s3://%s/%s", _S3_BUCKET, key)
    except Exception as exc:
        # MinIO 不可用时只记警告，不影响 Airflow 任务状态
        # If MinIO is unavailable, log a warning — don't fail the task
        logger.warning("MinIO write failed (non-fatal): %s", exc)

    # 更新 Airflow Variable 里的"上次 ETL 时间" / Update last-ETL timestamp
    Variable.set("bvtot_last_etl_timestamp", str(datetime.utcnow().timestamp()))
    logger.info("Updated bvtot_last_etl_timestamp variable.")


# ─────────────────────────────────────────────────────────────────────────────
# DAG 定义 / DAG definition
# ─────────────────────────────────────────────────────────────────────────────

with DAG(
    dag_id="bvtot_data_etl",
    description=(
        "每日从 MLflow 提取推理记录，Spark 聚合，写入 MinIO。"
        " / Daily: extract MLflow reasoning logs, aggregate with Spark, write to MinIO."
    ),
    schedule_interval="0 2 * * *",   # 每天 02:00 / Daily at 02:00
    start_date=datetime(2026, 1, 1),
    catchup=False,                   # 不补跑历史 / Don't backfill historical runs
    default_args=_DEFAULT_ARGS,
    tags=["bvtot", "etl", "data"],
) as dag:

    # 路由节点：有新数据 → 继续；无新数据 → 跳过
    # Branch: new data → continue; no new data → skip
    check_task = BranchPythonOperator(
        task_id="check_new_mlflow_runs",
        python_callable=check_new_mlflow_runs,
    )

    # 跳过分支（无新数据时的终点）/ Skip branch (terminal when no new data)
    skip_task = EmptyOperator(task_id="skip_etl")

    # 提取 run 数据 / Extract run data
    extract_task = PythonOperator(
        task_id="extract_run_metrics",
        python_callable=extract_run_metrics,
    )

    # 数据质量检查（与 extract 并行）/ Quality check (runs in parallel with extract)
    validate_task = PythonOperator(
        task_id="validate_data_quality",
        python_callable=validate_data_quality,
    )

    # Spark 聚合（依赖 extract 完成）/ Spark aggregation (depends on extract)
    spark_task = PythonOperator(
        task_id="run_spark_aggregation",
        python_callable=run_spark_aggregation,
    )

    # 写入 MinIO / Write to MinIO
    write_task = PythonOperator(
        task_id="write_summary_to_minio",
        python_callable=write_summary_to_minio,
    )

    # 触发下游评估 DAG / Trigger downstream evaluation DAG
    trigger_eval = TriggerDagRunOperator(
        task_id="trigger_model_eval_dag",
        trigger_dag_id="bvtot_model_eval",
        wait_for_completion=False,   # 不等评估完成，异步触发 / Fire-and-forget
    )

    # ── 任务依赖关系 / Task dependencies ──────────────────────────────────────
    #
    #  check_new_mlflow_runs ─┬─ skip_etl
    #                         └─ extract_run_metrics ─┬─ validate_data_quality
    #                                                  └─ run_spark_aggregation
    #                                                          ↓
    #                                                  write_summary_to_minio
    #                                                          ↓
    #                                                  trigger_model_eval_dag

    check_task >> [skip_task, extract_task]
    extract_task >> [validate_task, spark_task]
    spark_task >> write_task >> trigger_eval
