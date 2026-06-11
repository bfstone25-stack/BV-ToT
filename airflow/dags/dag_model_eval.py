"""
DAG 2: 模型评估流水线 / Model Evaluation Pipeline
===================================================

职责 / Responsibility:
    对评估数据集批量运行 BV-ToT 推理，把结果记录到 MLflow，
    并给当前模型版本打上 "Challenger" 标签。

    Batch-run BV-ToT inference on the eval dataset, log results to MLflow,
    and tag the current model version as "Challenger".

调度 / Schedule:
    每周日凌晨 3 点 / Weekly on Sunday at 03:00
    也可被 dag_data_etl 通过 TriggerDagRunOperator 触发
    Also triggered by dag_data_etl via TriggerDagRunOperator

DAG 依赖链 / DAG chain:
    dag_data_etl  →  dag_model_eval  →  dag_model_promotion

任务顺序 / Task order:
    prepare_eval_dataset
           ↓
    run_bvtot_inference (对每个样本调用 /reason)
           ↓
    aggregate_eval_metrics
           ↓
    log_eval_run_to_mlflow
           ↓
    trigger_promotion_dag

什么是"评估数据集" / What is the "eval dataset"?
    MinIO 里的 bvtot-lake/eval/golden_set.json，包含若干
    (image_id, question, expected_keywords) 三元组。
    如果文件不存在，任务会自动创建一个合成的小型评估集（10条）。

    A JSON file at s3://bvtot-lake/eval/golden_set.json containing
    (image_id, question, expected_keywords) tuples.
    If the file doesn't exist, the task auto-creates a synthetic 10-sample set.
"""

import json
import logging
import os
import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

logger = logging.getLogger(__name__)

# ── 配置 / Configuration ──────────────────────────────────────────────────────
_MLFLOW_URI       = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
_GATEWAY_URL      = os.getenv("GATEWAY_URL", "http://gateway-node:8000")
_S3_ENDPOINT      = os.getenv("S3_ENDPOINT", "http://minio:9000")
_S3_BUCKET        = os.getenv("S3_BUCKET", "bvtot-lake")
_S3_KEY           = os.getenv("S3_ACCESS_KEY", "")
_S3_SECRET        = os.getenv("S3_SECRET_KEY", "")

# 评估集在 MinIO 里的路径 / Path to eval dataset in MinIO
_EVAL_GOLDEN_KEY  = "eval/golden_set.json"
# 每次评估最多跑几个样本（控制成本）/ Max samples per eval run (cost control)
_MAX_EVAL_SAMPLES = int(os.getenv("BVTOT_MAX_EVAL_SAMPLES", "10"))
# 请求超时（秒）/ Request timeout (seconds) — BV-ToT takes ~30s in production
_INFERENCE_TIMEOUT = int(os.getenv("BVTOT_EVAL_TIMEOUT", "120"))

_DEFAULT_ARGS = {
    "owner": "bvtot-team",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": False,
}

# ── 合成评估集模板 / Synthetic eval set template ──────────────────────────────
# 当 MinIO 里没有真实标注数据时自动使用
# Used automatically when no annotated data exists in MinIO
_SYNTHETIC_EVAL_SAMPLES = [
    {
        "image_id": f"eval-synthetic-{i:03d}",
        "question": q,
        "expected_keywords": kw,
    }
    for i, (q, kw) in enumerate([
        ("What objects can be seen in this image?",      ["object", "visible", "image"]),
        ("Describe the main subject of this image.",     ["subject", "main", "described"]),
        ("What is the setting or location shown?",       ["setting", "location", "scene"]),
        ("Are there any people in this image?",          ["people", "person", "human"]),
        ("What colors dominate this image?",             ["color", "dominant", "palette"]),
        ("What activity or event is depicted?",          ["activity", "event", "depicted"]),
        ("Is this indoors or outdoors?",                 ["indoor", "outdoor", "environment"]),
        ("What time of day does this appear to be?",     ["time", "day", "lighting"]),
        ("Describe any text visible in the image.",      ["text", "sign", "written"]),
        ("What emotions does this image convey?",        ["emotion", "mood", "convey"]),
    ], 1)
]


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: 准备评估数据集 / Prepare eval dataset
# ─────────────────────────────────────────────────────────────────────────────

def prepare_eval_dataset(**context) -> None:
    """
    从 MinIO 加载黄金评估集；如果不存在，自动创建合成数据集并上传。
    Load golden eval set from MinIO; if not found, auto-create synthetic set and upload.

    这样即使没有真实标注数据，流水线也能正常运行并产出有意义的指标。
    This ensures the pipeline produces meaningful metrics even without real annotations.
    """
    import boto3
    from botocore.client import Config
    from botocore.exceptions import ClientError

    try:
        s3 = boto3.client(
            "s3",
            endpoint_url=_S3_ENDPOINT,
            aws_access_key_id=_S3_KEY,
            aws_secret_access_key=_S3_SECRET,
            config=Config(signature_version="s3v4"),
        )

        # 尝试从 MinIO 读取真实评估集 / Try to load real eval set from MinIO
        try:
            obj = s3.get_object(Bucket=_S3_BUCKET, Key=_EVAL_GOLDEN_KEY)
            samples = json.loads(obj["Body"].read().decode("utf-8"))
            logger.info("Loaded %d eval samples from MinIO s3://%s/%s",
                        len(samples), _S3_BUCKET, _EVAL_GOLDEN_KEY)
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "NoSuchBucket"):
                # 文件不存在 → 创建合成数据集并上传 / File not found → create synthetic set
                logger.info("Eval golden set not found — creating synthetic set (%d samples).",
                            len(_SYNTHETIC_EVAL_SAMPLES))
                samples = _SYNTHETIC_EVAL_SAMPLES

                # 把合成数据集写入 MinIO，下次直接复用
                # Save synthetic set to MinIO so it's reused next time
                try:
                    # 先确保 bucket 存在 / Ensure bucket exists
                    try:
                        s3.head_bucket(Bucket=_S3_BUCKET)
                    except ClientError:
                        s3.create_bucket(Bucket=_S3_BUCKET)

                    s3.put_object(
                        Bucket=_S3_BUCKET,
                        Key=_EVAL_GOLDEN_KEY,
                        Body=json.dumps(samples, ensure_ascii=False, indent=2).encode(),
                        ContentType="application/json",
                    )
                    logger.info("Synthetic eval set saved to MinIO.")
                except Exception as upload_exc:
                    logger.warning("Could not save synthetic set to MinIO: %s", upload_exc)
            else:
                raise

    except Exception as exc:
        # MinIO 不可用时直接用合成数据 / Fall back to in-memory synthetic set if MinIO down
        logger.warning("MinIO unavailable (%s) — using in-memory synthetic set.", exc)
        samples = _SYNTHETIC_EVAL_SAMPLES

    # 截取 _MAX_EVAL_SAMPLES 条，避免评估耗时过长
    # Limit to _MAX_EVAL_SAMPLES to keep eval time manageable
    samples = samples[:_MAX_EVAL_SAMPLES]
    context["ti"].xcom_push(key="eval_samples", value=json.dumps(samples))
    logger.info("Eval dataset ready: %d samples.", len(samples))


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: 批量运行推理 / Run BV-ToT inference on eval samples
# ─────────────────────────────────────────────────────────────────────────────

def run_bvtot_inference(**context) -> None:
    """
    对每个评估样本调用 BV-ToT gateway 的 /reason 接口，收集结果。
    Call the BV-ToT gateway /reason endpoint for each eval sample, collect results.

    包含指数退避重试（网络抖动时）和超时控制。
    Includes exponential-backoff retry (for transient network issues) and timeout control.
    """
    import requests

    raw = context["ti"].xcom_pull(key="eval_samples", task_ids="prepare_eval_dataset")
    samples = json.loads(raw)

    results = []
    total = len(samples)
    reason_url = f"{_GATEWAY_URL}/reason"

    for idx, sample in enumerate(samples):
        logger.info("Evaluating sample %d/%d: image_id=%s", idx + 1, total, sample["image_id"])

        payload = {
            "question":  sample["question"],
            "image_id":  sample["image_id"],
        }

        # 最多重试 3 次，等待 2^attempt 秒
        # Retry up to 3 times with exponential backoff
        result_entry = {
            "image_id":          sample["image_id"],
            "question":          sample["question"],
            "expected_keywords": sample.get("expected_keywords", []),
            "answer":            None,
            "best_score":        None,
            "num_branches":      None,
            "latency_s":         None,
            "status":            "pending",
        }

        for attempt in range(3):
            try:
                t0 = time.perf_counter()
                resp = requests.post(
                    reason_url,
                    json=payload,
                    timeout=_INFERENCE_TIMEOUT,
                )
                latency = time.perf_counter() - t0

                if resp.status_code == 200:
                    data = resp.json()
                    answer   = data.get("answer", "")
                    branches = data.get("branches", [])
                    # 从各分支取最高的末端步骤分数 / Get highest terminal step score
                    best_score = max(
                        (step["score"] for branch in branches for step in branch if branch),
                        default=0.0,
                    )

                    result_entry.update({
                        "answer":       answer,
                        "best_score":   round(best_score, 4),
                        "num_branches": len(branches),
                        "latency_s":    round(latency, 3),
                        "status":       "success",
                    })

                    # 关键词覆盖率得分（评估答案是否涵盖预期内容）
                    # Keyword coverage score (measures if answer covers expected content)
                    kw = sample.get("expected_keywords", [])
                    if kw:
                        hit = sum(1 for k in kw if k.lower() in answer.lower())
                        result_entry["keyword_coverage"] = round(hit / len(kw), 3)
                    break

                else:
                    logger.warning("HTTP %s for sample %s (attempt %d)",
                                   resp.status_code, sample["image_id"], attempt + 1)

            except requests.exceptions.Timeout:
                logger.warning("Timeout on sample %s (attempt %d)", sample["image_id"], attempt + 1)
            except Exception as exc:
                logger.warning("Request failed: %s (attempt %d)", exc, attempt + 1)

            if attempt < 2:
                wait = 2 ** (attempt + 1)
                logger.info("Retrying in %ds...", wait)
                time.sleep(wait)
        else:
            result_entry["status"] = "failed"
            logger.error("All retries exhausted for sample %s", sample["image_id"])

        results.append(result_entry)

    success_count = sum(1 for r in results if r["status"] == "success")
    logger.info("Inference complete: %d/%d succeeded.", success_count, total)
    context["ti"].xcom_push(key="eval_results", value=json.dumps(results))


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: 聚合评估指标 / Aggregate evaluation metrics
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_eval_metrics(**context) -> None:
    """
    从推理结果计算评估集整体指标，作为 Challenger 模型的"成绩单"。
    Compute overall eval metrics from inference results — this is the
    Challenger model's scorecard used in the promotion decision.

    核心指标 / Core metrics:
    - eval_avg_best_score:      平均 BV-ToT 验证分 / Avg BV-ToT verified score
    - eval_success_rate:        成功推理的比例   / Ratio of successful inferences
    - eval_avg_latency_s:       平均推理延迟     / Avg inference latency
    - eval_keyword_coverage:    答案关键词覆盖率  / Answer keyword coverage rate
    """
    raw = context["ti"].xcom_pull(key="eval_results", task_ids="run_bvtot_inference")
    results = json.loads(raw)

    successful = [r for r in results if r["status"] == "success"]
    total = len(results)

    if not successful:
        logger.error("No successful eval results — cannot compute metrics.")
        metrics = {
            "eval_avg_best_score": 0.0,
            "eval_success_rate":   0.0,
            "eval_avg_latency_s":  0.0,
            "eval_sample_count":   total,
        }
    else:
        scores   = [r["best_score"]  for r in successful if r["best_score"] is not None]
        latencies = [r["latency_s"]  for r in successful if r["latency_s"]  is not None]
        coverages = [r.get("keyword_coverage", 0) for r in successful]

        metrics = {
            "eval_avg_best_score":    round(sum(scores) / len(scores), 4)    if scores    else 0.0,
            "eval_success_rate":      round(len(successful) / total, 4),
            "eval_avg_latency_s":     round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "eval_keyword_coverage":  round(sum(coverages) / len(coverages), 4) if coverages else 0.0,
            "eval_sample_count":      total,
            "eval_success_count":     len(successful),
        }

    logger.info("Eval metrics: %s", metrics)
    context["ti"].xcom_push(key="eval_metrics", value=json.dumps(metrics))


# ─────────────────────────────────────────────────────────────────────────────
# Task 4: 记录到 MLflow / Log eval run to MLflow
# ─────────────────────────────────────────────────────────────────────────────

def log_eval_run_to_mlflow(**context) -> None:
    """
    把这次评估结果作为一个完整的 MLflow run 记录下来，
    打上 "challenger" 标签，供 dag_model_promotion 参考。

    Log this eval run to MLflow with "challenger" tag
    so dag_model_promotion can compare against the current champion.

    使用独立的实验 "bvtot-eval" 与推理实验 "bvtot-reasoning" 区分开来。
    Uses a separate "bvtot-eval" experiment to keep eval runs distinct
    from individual reasoning runs.
    """
    import mlflow

    metrics_raw = context["ti"].xcom_pull(key="eval_metrics", task_ids="aggregate_eval_metrics")
    results_raw = context["ti"].xcom_pull(key="eval_results", task_ids="run_bvtot_inference")
    metrics = json.loads(metrics_raw)
    results = json.loads(results_raw)

    mlflow.set_tracking_uri(_MLFLOW_URI)

    # 使用专门的 eval 实验，不混入日常推理 run
    # Use dedicated eval experiment, separate from daily reasoning runs
    mlflow.set_experiment("bvtot-eval")

    run_name = f"eval_{context['ds'].replace('-', '')}"  # e.g. "eval_20260611"

    with mlflow.start_run(run_name=run_name) as run:
        # ── 参数 / Parameters ─────────────────────────────────────────────
        mlflow.log_param("eval_date",        context["ds"])
        mlflow.log_param("eval_set_source",  _EVAL_GOLDEN_KEY)
        mlflow.log_param("max_samples",      _MAX_EVAL_SAMPLES)
        mlflow.log_param("gateway_url",      _GATEWAY_URL)

        # ── 指标 / Metrics ────────────────────────────────────────────────
        for metric_name, value in metrics.items():
            mlflow.log_metric(metric_name, value)

        # ── 标签 / Tags ───────────────────────────────────────────────────
        # "challenger" 标签让 promotion DAG 能找到这条记录
        # "challenger" tag lets the promotion DAG locate this run
        mlflow.set_tag("model_role",   "challenger")
        mlflow.set_tag("eval_trigger", "dag_model_eval")
        mlflow.set_tag("dag_run_id",   context["run_id"])

        # ── 保存详细结果文件 / Save detailed results artifact ─────────────
        mlflow.log_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            "eval_results_detail.json",
        )

        run_id = run.info.run_id

    logger.info("Eval run logged to MLflow: run_id=%s  metrics=%s", run_id[:8], metrics)
    # 把 run_id 传给下游，供 promotion DAG 使用
    # Pass run_id downstream for the promotion DAG
    context["ti"].xcom_push(key="challenger_run_id", value=run_id)


# ─────────────────────────────────────────────────────────────────────────────
# DAG 定义 / DAG definition
# ─────────────────────────────────────────────────────────────────────────────

with DAG(
    dag_id="bvtot_model_eval",
    description=(
        "批量评估 BV-ToT 推理质量，结果写入 MLflow 作为 Challenger。"
        " / Batch-evaluate BV-ToT inference quality; log to MLflow as Challenger."
    ),
    schedule_interval="0 3 * * 0",   # 每周日 03:00 / Weekly Sunday 03:00
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=_DEFAULT_ARGS,
    tags=["bvtot", "evaluation", "mlflow"],
) as dag:

    prepare_task = PythonOperator(
        task_id="prepare_eval_dataset",
        python_callable=prepare_eval_dataset,
    )

    inference_task = PythonOperator(
        task_id="run_bvtot_inference",
        python_callable=run_bvtot_inference,
        # 评估最多跑 2 小时；真实 GPU 单次推理 ~1 min，10 样本约需 10-15 min
        # Allow up to 2 hours; real GPU inference ~1 min/sample, 10 samples ≈ 10-15 min
        execution_timeout=timedelta(hours=2),
    )

    aggregate_task = PythonOperator(
        task_id="aggregate_eval_metrics",
        python_callable=aggregate_eval_metrics,
    )

    log_mlflow_task = PythonOperator(
        task_id="log_eval_run_to_mlflow",
        python_callable=log_eval_run_to_mlflow,
    )

    # 评估完成后触发晋升决策 DAG / Trigger promotion decision DAG after eval
    trigger_promotion = TriggerDagRunOperator(
        task_id="trigger_promotion_dag",
        trigger_dag_id="bvtot_model_promotion",
        wait_for_completion=False,
    )

    # ── 任务顺序 / Task order ──────────────────────────────────────────────
    #   prepare_eval_dataset
    #          ↓
    #   run_bvtot_inference
    #          ↓
    #   aggregate_eval_metrics
    #          ↓
    #   log_eval_run_to_mlflow
    #          ↓
    #   trigger_promotion_dag

    prepare_task >> inference_task >> aggregate_task >> log_mlflow_task >> trigger_promotion
