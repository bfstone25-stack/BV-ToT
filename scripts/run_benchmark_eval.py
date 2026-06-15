"""
BV-ToT 批量基准评测脚本 / BV-ToT Batch Benchmark Evaluation Script

从 MinIO 读取已下载的基准数据集，逐条调用 gateway /reason API，
把准确率、延迟、每条推理分支得分全部记录到 MLflow。

Reads downloaded benchmark samples from MinIO, calls the gateway /reason API
for each sample, and logs accuracy / latency / per-branch scores to MLflow.

用法 / Usage:
    PYTHONPATH=. .venv/bin/python3 scripts/run_benchmark_eval.py
    PYTHONPATH=. .venv/bin/python3 scripts/run_benchmark_eval.py --dataset vqav2 --limit 50
"""
import argparse
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from typing import Any

import aiohttp
import boto3
import mlflow

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── 配置 / Configuration ──────────────────────────────────────────────────────
GATEWAY_URL      = os.getenv("GATEWAY_URL",          "http://localhost:8000")
MLFLOW_URI       = os.getenv("MLFLOW_TRACKING_URI",  "http://localhost:5001")
S3_ENDPOINT      = os.getenv("S3_ENDPOINT",          "http://localhost:9000")
S3_BUCKET        = os.getenv("S3_BUCKET",            "bvtot-lake")
S3_KEY           = os.getenv("S3_ACCESS_KEY",        "minioadmin")
S3_SECRET        = os.getenv("S3_SECRET_KEY",        "minioadmin")
CONCURRENCY      = int(os.getenv("EVAL_CONCURRENCY", "5"))   # 并发请求数 / concurrent requests
REQUEST_TIMEOUT  = float(os.getenv("EVAL_TIMEOUT",   "60"))  # 单次推理超时秒 / timeout per request


def _s3():
    return boto3.client("s3", endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_KEY, aws_secret_access_key=S3_SECRET,
        region_name="us-east-1")


def load_samples(dataset: str, limit: int) -> list[dict]:
    """从 MinIO 加载 samples.jsonl / Load samples.jsonl from MinIO."""
    key = f"benchmarks/{dataset}/samples.jsonl"
    try:
        body = _s3().get_object(Bucket=S3_BUCKET, Key=key)["Body"].read().decode()
        samples = [json.loads(l) for l in body.strip().split("\n") if l.strip()]
        logger.info("已加载 %d 条样本 from %s / Loaded %d samples from %s",
                    len(samples), key, len(samples), key)
        return samples[:limit]
    except Exception as e:
        logger.error("无法加载样本 / Cannot load samples: %s", e)
        return []


def normalize(text: str) -> str:
    """把答案标准化为小写、去除标点，用于模糊匹配。
    Normalize answer to lowercase stripped form for fuzzy matching.
    """
    import re
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def is_correct(prediction: str, ground_truth: str) -> bool:
    """判断预测是否正确：ground truth 出现在预测中（或完全匹配）。
    Check correctness: ground truth appears in prediction (or exact match).
    """
    pred = normalize(prediction)
    gt   = normalize(ground_truth)
    return gt in pred or pred in gt


async def call_gateway(session: aiohttp.ClientSession, sample: dict) -> dict:
    """
    调用 gateway /reason API，返回包含预测结果和计时的 dict。
    Call gateway /reason API and return result dict with timing.
    """
    start = time.perf_counter()
    try:
        async with session.post(
            f"{GATEWAY_URL}/reason",
            json={"question": sample["question"], "image_id": sample["image_id"]},
            timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
        ) as resp:
            elapsed = time.perf_counter() - start
            if resp.status == 200:
                data = await resp.json()
                return {
                    "sample_id":    sample["sample_id"],
                    "question":     sample["question"],
                    "ground_truth": sample["answer"],
                    "prediction":   data.get("answer", ""),
                    "branches":     data.get("branches", []),
                    "latency_s":    round(elapsed, 3),
                    "status":       "ok",
                }
            else:
                text = await resp.text()
                return {"sample_id": sample["sample_id"], "status": "http_error",
                        "error": f"{resp.status}: {text[:200]}", "latency_s": elapsed}
    except asyncio.TimeoutError:
        return {"sample_id": sample["sample_id"], "status": "timeout",
                "error": "request timed out", "latency_s": REQUEST_TIMEOUT}
    except Exception as exc:
        return {"sample_id": sample["sample_id"], "status": "error",
                "error": str(exc), "latency_s": time.perf_counter() - start}


async def run_eval(samples: list[dict]) -> list[dict]:
    """
    并发批量评测，限制同时最多 CONCURRENCY 个请求。
    Concurrent batch evaluation with CONCURRENCY cap.

    用 asyncio.Semaphore 限制并发，避免一次性把 mock_worker 打爆。
    asyncio.Semaphore limits concurrency to avoid overwhelming mock_worker.
    """
    sem = asyncio.Semaphore(CONCURRENCY)

    async def bounded(session, sample):
        async with sem:
            return await call_gateway(session, sample)

    async with aiohttp.ClientSession() as session:
        tasks = [bounded(session, s) for s in samples]
        results = []
        done = 0
        for coro in asyncio.as_completed(tasks):
            r = await coro
            results.append(r)
            done += 1
            if done % 10 == 0 or done == len(tasks):
                logger.info("进度 / Progress: %d/%d", done, len(tasks))
        return results


def log_to_mlflow(dataset: str, limit: int, results: list[dict]) -> str:
    """
    把所有评测结果写入 MLflow：
    - 父 run：整体 accuracy / latency / sample count
    - 每条样本：独立 child run，含 prediction vs ground_truth

    Log all results to MLflow:
    - Parent run: overall accuracy / latency / sample count
    - Per sample: child run with prediction vs ground_truth
    """
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("bvtot-benchmark-eval")

    ok_results     = [r for r in results if r.get("status") == "ok"]
    correct        = [r for r in ok_results if is_correct(r["prediction"], r["ground_truth"])]
    accuracy       = len(correct) / len(ok_results) if ok_results else 0.0
    avg_latency    = sum(r["latency_s"] for r in ok_results) / len(ok_results) if ok_results else 0.0
    error_rate     = (len(results) - len(ok_results)) / len(results) if results else 0.0
    run_name       = f"bvtot-{dataset}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    with mlflow.start_run(run_name=run_name) as parent_run:
        # ── 实验参数 / Parameters ───────────────────────────────────────────
        mlflow.log_params({
            "dataset":         dataset,
            "total_samples":   len(results),
            "evaluated":       len(ok_results),
            "concurrency":     CONCURRENCY,
            "gateway_url":     GATEWAY_URL,
            # BV-ToT 算法参数（和论文一致）/ BV-ToT algorithm params (matching paper)
            "beam_size":       2,
            "num_candidates":  3,
            "max_depth":       3,
            "threshold":       0.35,
            "alpha_vv":        0.3,
            "beta_vt":         0.3,
            "delta_vl":        0.2,
        })

        # ── 核心指标 / Core metrics ─────────────────────────────────────────
        mlflow.log_metrics({
            "accuracy":        round(accuracy, 4),
            "correct_count":   len(correct),
            "avg_latency_s":   round(avg_latency, 3),
            "error_rate":      round(error_rate, 4),
            "p90_latency_s":   round(sorted(r["latency_s"] for r in ok_results)[
                                    int(len(ok_results) * 0.9) - 1] if ok_results else 0, 3),
        })

        # ── 每条样本记录 / Per-sample child runs ───────────────────────────
        for r in ok_results[:50]:   # 记录前 50 条，避免 MLflow 太慢 / cap at 50 to keep MLflow fast
            with mlflow.start_run(run_name=r["sample_id"], nested=True):
                mlflow.log_params({
                    "question":     r["question"][:250],
                    "ground_truth": r["ground_truth"],
                    "prediction":   r["prediction"][:250],
                })
                mlflow.log_metrics({
                    "correct":    1.0 if is_correct(r["prediction"], r["ground_truth"]) else 0.0,
                    "latency_s":  r["latency_s"],
                    "n_branches": len(r.get("branches", [])),
                })

        # ── 摘要文件 / Summary artifact ─────────────────────────────────────
        summary = {
            "dataset":     dataset,
            "accuracy":    round(accuracy, 4),
            "correct":     len(correct),
            "evaluated":   len(ok_results),
            "avg_latency": round(avg_latency, 3),
            "error_rate":  round(error_rate, 4),
            "samples": [
                {
                    "id":           r["sample_id"],
                    "question":     r["question"],
                    "ground_truth": r["ground_truth"],
                    "prediction":   r["prediction"],
                    "correct":      is_correct(r["prediction"], r["ground_truth"]),
                    "latency_s":    r["latency_s"],
                }
                for r in ok_results
            ],
        }
        tmp_path = f"/tmp/bvtot_eval_{dataset}.json"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(tmp_path, artifact_path="eval_results")

        run_id = parent_run.info.run_id

    logger.info(
        "\n══════════════════════════════════════════\n"
        "  评测完成 / Evaluation Complete\n"
        "  Dataset:      %s\n"
        "  Samples:      %d evaluated / %d total\n"
        "  Accuracy:     %.1f%%  (%d correct)\n"
        "  Avg latency:  %.2fs\n"
        "  MLflow run:   %s\n"
        "  MLflow UI:    %s/#/experiments\n"
        "══════════════════════════════════════════",
        dataset, len(ok_results), len(results),
        accuracy * 100, len(correct),
        avg_latency, run_id, MLFLOW_URI,
    )
    return run_id


def main():
    parser = argparse.ArgumentParser(description="BV-ToT 批量基准评测 / Batch benchmark eval")
    parser.add_argument("--dataset", default="vqav2",
                        help="数据集名称 / Dataset name (default: vqav2)")
    parser.add_argument("--limit",   type=int, default=50,
                        help="评测样本数上限 / Max samples to evaluate (default: 50)")
    args = parser.parse_args()

    logger.info("开始评测 / Starting eval: dataset=%s limit=%d gateway=%s",
                args.dataset, args.limit, GATEWAY_URL)

    samples = load_samples(args.dataset, args.limit)
    if not samples:
        logger.error("没有样本，退出 / No samples found, exiting")
        return

    logger.info("运行 %d 条推理（并发 %d）/ Running %d inferences (concurrency %d)",
                len(samples), CONCURRENCY, len(samples), CONCURRENCY)

    results = asyncio.run(run_eval(samples))
    log_to_mlflow(args.dataset, args.limit, results)


if __name__ == "__main__":
    main()
