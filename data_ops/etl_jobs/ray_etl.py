"""
Ray Data ETL 管道 / Ray Data ETL Pipeline

与 log_analytics.py（PySpark 实现）并行存在，同样从 MinIO 读取汇总 JSON，
写出 Parquet 分析报告，只是并行化框架换成了 Ray Data。

Parallel to log_analytics.py (PySpark), reads summary JSON from MinIO and
writes Parquet analytics reports using Ray Data instead of PySpark.

为什么同时有 Spark 和 Ray Data 两个 ETL？
Why have both Spark and Ray Data ETL?

  Spark（log_analytics.py）：
    - 成熟的 SQL 引擎，适合复杂 JOIN / 聚合 / 窗口函数
    - 独立集群，和 AI 推理资源完全隔离
    - 适合定时批跑（Airflow 调度 SparkSubmitOperator）

  Ray Data（本文件）：
    - 与 Ray Serve 推理集群共用同一个 Ray 集群，无需额外部署
    - Python 原生，支持 Pandas / NumPy 变换，代码更简洁
    - 适合"推理完马上跑 ETL"的流水线（同一个 RayJob）

  两者输出格式相同（Parquet），下游 Grafana / MLflow 无感知差异。
  Both output identical Parquet format; downstream Grafana/MLflow sees no difference.

运行方式 / How to run:

  本地直接运行 / Local run:
    PYTHONPATH=. python data_ops/etl_jobs/ray_etl.py

  在已有 Ray 集群上运行 / Run on existing Ray cluster:
    from data_ops.etl_jobs.ray_etl import run_ray_etl
    run_ray_etl(summaries_prefix="s3://bvtot-lake/etl-summaries/")

  作为 RayJob / As RayJob (see infra/k8s/ray/ray-job-benchmark.yaml):
    entrypoint: python -m data_ops.etl_jobs.ray_etl
"""
import json
import logging
import os
import tempfile
from typing import Any

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
import ray
import ray.data as rd

logger = logging.getLogger(__name__)

# ── S3 / MinIO 配置 / S3 / MinIO configuration ───────────────────────────────
_S3_ENDPOINT   = os.getenv("S3_ENDPOINT", "http://localhost:9000")
_S3_BUCKET     = os.getenv("S3_BUCKET", "bvtot-lake")
_S3_KEY        = os.getenv("S3_ACCESS_KEY", "minioadmin")
_S3_SECRET     = os.getenv("S3_SECRET_KEY", "minioadmin123")

# ETL 输入/输出路径（MinIO 内的前缀）/ Input/output paths (MinIO prefixes)
_SUMMARIES_PREFIX = "etl-summaries/"      # Airflow DAG 生成的 JSON 汇总 / JSON summaries from Airflow DAG
_OUTPUT_PREFIX    = "analytics/"          # Parquet 分析报告输出 / Parquet analytics output


def _s3_client():
    """创建 boto3 S3 客户端（指向 MinIO）。
    Create boto3 S3 client pointing to MinIO.
    """
    return boto3.client(
        "s3",
        endpoint_url=_S3_ENDPOINT,
        aws_access_key_id=_S3_KEY,
        aws_secret_access_key=_S3_SECRET,
        region_name="us-east-1",   # MinIO 不验证 region，填任意值即可 / MinIO ignores region
    )


def _list_summary_keys() -> list[str]:
    """
    列出 MinIO 里所有待处理的汇总 JSON 文件路径。
    List all summary JSON file keys in MinIO waiting to be processed.

    返回完整的 s3:// 路径，供 ray.data.read_json() 直接使用。
    Returns full s3:// paths for direct use with ray.data.read_json().
    """
    s3 = _s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=_S3_BUCKET, Prefix=_SUMMARIES_PREFIX):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json"):
                # Ray Data 读取 S3 需要完整路径（带 bucket）
                # Ray Data reads S3 with full path (including bucket)
                keys.append(f"s3://{_S3_BUCKET}/{key}")
    logger.info("找到 %d 个汇总文件 / Found %d summary files", len(keys), len(keys))
    return keys


def _parse_row(row: dict) -> list[dict]:
    """
    把一行（一个 summary.json 的内容）展开成多条分析记录。
    Expand one row (one summary.json content) into multiple analysis records.

    Ray Data 的 flat_map 会对每条输入记录调用此函数，
    返回值是一个 list——可以把嵌套数组打平为多行。
    Ray Data's flat_map calls this for each input record;
    returning a list flattens nested arrays into multiple rows.

    输入格式（来自 Airflow DAG）/ Input format (from Airflow DAG):
      {
        "image_stats":    [{"image_id": "...", "avg_score": 0.7, ...}],
        "hyperparam_stats": {"beam_size": 2, "best_score": 0.85},
        "global_stats":   {"total_images": 100, "pass_rate": 0.72}
      }
    """
    records = []

    # 展开 image_stats 数组（每张图片一条记录）
    # Expand image_stats array (one record per image)
    for item in row.get("image_stats") or []:
        records.append({
            "record_type": "per_image",
            "image_id":    item.get("image_id", ""),
            "avg_score":   float(item.get("avg_score", 0.0)),
            "pass_count":  int(item.get("pass_count", 0)),
            "fail_count":  int(item.get("fail_count", 0)),
        })

    # hyperparam_stats 是单个 dict，展开为一条记录
    # hyperparam_stats is a single dict, expand to one record
    hp = row.get("hyperparam_stats") or {}
    if hp:
        records.append({
            "record_type": "hyperparam",
            "beam_size":   int(hp.get("beam_size", 0)),
            "max_depth":   int(hp.get("max_depth", 0)),
            "best_score":  float(hp.get("best_score", 0.0)),
            "avg_score":   float(hp.get("avg_score", 0.0)),
        })

    # global_stats 是单个 dict
    # global_stats is a single dict
    gs = row.get("global_stats") or {}
    if gs:
        records.append({
            "record_type":   "global",
            "total_images":  int(gs.get("total_images", 0)),
            "pass_rate":     float(gs.get("pass_rate", 0.0)),
            "avg_depth":     float(gs.get("avg_depth", 0.0)),
        })

    return records


def _upload_parquet(local_path: str, s3_key: str) -> None:
    """把本地 Parquet 文件上传到 MinIO / Upload local Parquet file to MinIO."""
    s3 = _s3_client()
    with open(local_path, "rb") as f:
        s3.put_object(Bucket=_S3_BUCKET, Key=s3_key, Body=f)
    logger.info("已上传 / Uploaded: s3://%s/%s", _S3_BUCKET, s3_key)


def run_ray_etl(
    summaries_prefix: str | None = None,
    output_prefix: str | None = None,
) -> dict[str, Any]:
    """
    主 ETL 函数：读取汇总 JSON → Ray Data 并行处理 → 写出 Parquet。
    Main ETL function: read summary JSON → parallel Ray Data processing → write Parquet.

    :param summaries_prefix: MinIO 汇总文件前缀（默认 etl-summaries/）
                             MinIO summary file prefix (default etl-summaries/)
    :param output_prefix:    Parquet 输出前缀（默认 analytics/）
                             Parquet output prefix (default analytics/)
    :return: 结果摘要 dict / result summary dict
    """
    prefix_in  = summaries_prefix or f"s3://{_S3_BUCKET}/{_SUMMARIES_PREFIX}"
    prefix_out = output_prefix or _OUTPUT_PREFIX

    # ── 步骤 1：列出文件 / Step 1: list files ──────────────────────────────────
    keys = _list_summary_keys()
    if not keys:
        logger.warning("没有找到汇总文件，ETL 退出 / No summary files found, ETL exits")
        return {"status": "no_data", "records_written": 0}

    # ── 步骤 2：Ray Data 并行读取 JSON / Step 2: parallel JSON read with Ray Data ─
    # ray.data.read_json() 内部用多个 Ray task 并行读取文件，
    # ray.data.read_json() uses multiple Ray tasks to read files in parallel,
    # 比单线程 for 循环快 N 倍（N = CPU 核数 or GPU worker 数）
    # N× faster than single-threaded loop (N = CPU cores or GPU worker count)
    logger.info("Ray Data 开始读取 %d 个文件... / Ray Data reading %d files...", len(keys), len(keys))
    ds: rd.Dataset = rd.read_json(keys)

    # ── 步骤 3：展开嵌套结构 / Step 3: flatten nested structure ─────────────────
    # flat_map 把每个 JSON 对象展开为多条记录（per_image / hyperparam / global）
    # flat_map expands each JSON object into multiple records
    ds_flat = ds.flat_map(_parse_row)

    # ── 步骤 4：按 record_type 分组聚合 / Step 4: group and aggregate by type ───
    # Ray Data 的 groupby().aggregate() 在多个 task 上并行计算
    # Ray Data's groupby().aggregate() computes in parallel across tasks
    ds_per_image = (
        ds_flat
        .filter(lambda r: r.get("record_type") == "per_image")
        .groupby("image_id")
        .mean("avg_score")    # 同一张图的多次推理取平均分 / average score across runs
    )

    ds_hyperparam = (
        ds_flat
        .filter(lambda r: r.get("record_type") == "hyperparam")
    )

    ds_global = (
        ds_flat
        .filter(lambda r: r.get("record_type") == "global")
    )

    # ── 步骤 5：写出 Parquet 并上传 MinIO / Step 5: write Parquet and upload ─────
    results: dict[str, Any] = {"status": "ok", "records_written": 0}

    def _write_and_upload(dataset: rd.Dataset, name: str) -> int:
        """把 Ray Dataset 转成 PyArrow Table，写 Parquet，上传 MinIO。
        Convert Ray Dataset to PyArrow Table, write Parquet, upload to MinIO.
        """
        # to_arrow() 触发实际的 Ray 计算（懒执行到这里才真正运行）
        # to_arrow() triggers actual Ray computation (lazy execution materializes here)
        table: pa.Table = dataset.to_arrow()
        if table.num_rows == 0:
            logger.info("数据集 %s 没有记录，跳过 / Dataset %s has no records, skipping", name, name)
            return 0

        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
            pq.write_table(table, f.name, compression="snappy")
            _upload_parquet(f.name, f"{prefix_out}{name}/part-0.parquet")

        logger.info(
            "%s: 写出 %d 条记录 / wrote %d records",
            name, table.num_rows, table.num_rows,
        )
        return table.num_rows

    total = 0
    total += _write_and_upload(ds_per_image,  "per-image")
    total += _write_and_upload(ds_hyperparam, "per-hyperparam")
    total += _write_and_upload(ds_global,     "quality-metrics")

    results["records_written"] = total
    logger.info(
        "Ray ETL 完成 / Ray ETL complete. 共写出 %d 条记录 / total %d records written",
        total, total,
    )
    return results


# ── 作为脚本直接运行的入口 / Entry point when run as script ────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")

    # 启动（或连接已有的）Ray 集群
    # Initialize (or connect to existing) Ray cluster
    ray.init(address=os.getenv("RAY_ADDRESS", "auto"), ignore_reinit_error=True)

    result = run_ray_etl()
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # 非零退出码方便 RayJob / Airflow 检测到失败
    # Non-zero exit code lets RayJob/Airflow detect failure
    if result.get("status") != "ok":
        sys.exit(1)
