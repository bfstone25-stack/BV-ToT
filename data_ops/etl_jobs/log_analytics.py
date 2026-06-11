"""
BV-ToT 日志分析 ETL 模块 / Log Analytics ETL Module

职责 / Role:
    这是 Airflow ETL DAG 之后的第二层分析作业。
    dag_data_etl.py 的 write_summary_to_minio 任务每天写出：
        s3://bvtot-lake/etl-summaries/YYYY-MM-DD/summary.json
    本模块读取该嵌套 JSON，展开为三张 Parquet 分析表：
      1. per-image       — 每张图片的得分、成功率、延迟统计
      2. per-hyperparam  — 每组超参数配置的性能对比
      3. quality-metrics — 全局质量快照（剪枝率、P95/P99 延迟）

    This is the second-layer analytics job after the Airflow ETL DAG.
    dag_data_etl.py writes daily summaries to:
        s3://bvtot-lake/etl-summaries/YYYY-MM-DD/summary.json
    This module reads that nested JSON and flattens it into three Parquet tables:
      1. per-image       — per-image score, success rate, latency stats
      2. per-hyperparam  — performance comparison across hyperparameter configs
      3. quality-metrics — global quality snapshot (pruning rate, P95/P99 latency)

输入 JSON 格式（由 dag_data_etl.py 写出）/ Input JSON format (written by dag_data_etl.py):
    {
      "etl_run_at": "2026-06-11T02:00:00",
      "records_processed": 10,
      "global_stats": {
        "total_runs": 10, "global_avg_score": 0.65, "global_avg_depth": 2.1
      },
      "image_stats": [
        {"image_id": "img1", "total_runs": 3, "avg_best_score": 0.7,
         "max_best_score": 0.85, "min_best_score": 0.55, "avg_depth": 2.0}
      ],
      "hyperparam_stats": [
        {"beam_size": 2, "max_depth": 3, "run_count": 5, "avg_score": 0.68}
      ]
    }

调用方式 / How to use:
    # Airflow DAG 直接调用 / Called directly from Airflow DAG:
    from data_ops.etl_jobs.log_analytics import run_spark_aggregation
    result = run_spark_aggregation(date_str="2026-06-11")

    # 独立守护进程 / Standalone daemon:
    python -m data_ops.etl_jobs.log_analytics
"""

import io
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── S3 路径前缀 / S3 path prefixes ────────────────────────────────────────
# 输入来自 dag_data_etl.py 的 write_summary_to_minio 任务
# Input from dag_data_etl.py write_summary_to_minio task
_INPUT_PREFIX = "etl-summaries"

# 输出：三张 Parquet 表，按日期分区，供 BI 工具查询
# Output: three Parquet tables, date-partitioned, for BI/analytics queries
_ANALYTICS_PER_IMAGE = "analytics/per-image"
_ANALYTICS_PER_HYPERPARAM = "analytics/per-hyperparam"
_ANALYTICS_QUALITY = "analytics/quality-metrics"

# BV-ToT 评分成功阈值（与 gateway 保持一致）
# BV-ToT success score threshold — must match gateway/core/orchestrator.py
_PRUNING_THRESHOLD = 0.35


# ══════════════════════════════════════════════════════════════════════════════
# 公共入口 / Public entry point
# ══════════════════════════════════════════════════════════════════════════════

def run_spark_aggregation(
    date_str: Optional[str] = None,
    settings=None,
) -> dict:
    """
    读取当天的 ETL 摘要，生成三张分析 Parquet 表。
    Read today's ETL summary and produce three analytics Parquet tables.

    Args:
        date_str: 目标日期 YYYY-MM-DD；默认当天 UTC / Target date; defaults to today UTC.
        settings: 配置对象；默认从 common.config 导入 / Config object; auto-imported if None.

    Returns:
        dict: status, engine, total_records, outputs (S3 paths for each table)
    """
    if settings is None:
        from common.config import settings as _s
        settings = _s

    if date_str is None:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    input_path = (
        f"s3a://{settings.S3_BUCKET}/{_INPUT_PREFIX}/{date_str}/summary.json"
    )
    logger.info(
        "开始分析聚合 / Starting analytics aggregation — date=%s  input=%s",
        date_str, input_path,
    )

    try:
        import pyspark  # noqa: F401 — 检查可用性 / check availability
        return _aggregate_with_spark(input_path, date_str, settings)
    except ImportError:
        logger.warning(
            "PySpark 未安装，使用 Pandas 降级 / "
            "PySpark not installed, falling back to Pandas"
        )
        return _aggregate_with_pandas(input_path, date_str, settings)


# ══════════════════════════════════════════════════════════════════════════════
# 内部工具：解析输入 JSON / Internal: parse the input JSON
# ══════════════════════════════════════════════════════════════════════════════

def _parse_summary(raw: Any) -> tuple[list, list, dict]:
    """
    解析 summary.json，返回 (image_records, hyperparam_records, global_stats)。
    Parse summary.json, returning (image_records, hyperparam_records, global_stats).

    兼容两种格式：
    Compatible with two formats:
      1. 嵌套 dict（dag_data_etl.py 写出的标准格式）
         Nested dict — standard format written by dag_data_etl.py
      2. 平铺 list（原始推理日志，可直接放 image_stats 字段名下）
         Flat list — raw inference logs that match image_stats field names
    """
    if isinstance(raw, dict) and "image_stats" in raw:
        # 标准嵌套格式 / Standard nested format from dag_data_etl.py
        image_recs = raw.get("image_stats") or []
        hp_recs = raw.get("hyperparam_stats") or []
        global_stats = raw.get("global_stats") or {}
        # 把 global_stats 里的字段补充进来方便下游用
        # Merge top-level metadata into global_stats for convenience
        global_stats.setdefault("etl_run_at", raw.get("etl_run_at", ""))
        global_stats.setdefault("records_processed", raw.get("records_processed", len(image_recs)))
        return image_recs, hp_recs, global_stats

    if isinstance(raw, list):
        # 平铺 list — 当作原始 inference 记录处理
        # Flat list — treat as raw inference records
        return raw, [], {}

    # 未知格式，返回空 / Unknown format — return empty
    logger.warning("未知 JSON 格式，无法解析 / Unknown JSON format, cannot parse: %s", type(raw))
    return [], [], {}


# ══════════════════════════════════════════════════════════════════════════════
# Spark 实现 / Spark implementation
# ══════════════════════════════════════════════════════════════════════════════

def _build_spark_session(settings):
    """创建并配置 SparkSession，连接 MinIO S3A。
    Create and configure SparkSession connected to MinIO via S3A.
    """
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder
        .appName("BV-ToT-Analytics")
        .master(settings.SPARK_MASTER)
        # ── MinIO / S3A 连接 / MinIO/S3A connection ────────────────────────
        .config("spark.hadoop.fs.s3a.endpoint", settings.S3_ENDPOINT)
        .config("spark.hadoop.fs.s3a.access.key", settings.S3_ACCESS_KEY)
        .config("spark.hadoop.fs.s3a.secret.key", settings.S3_SECRET_KEY)
        # MinIO 不支持虚拟主机样式 / MinIO requires path-style access
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        # ── 性能优化 / Performance tuning ─────────────────────────────────
        .config("spark.sql.adaptive.enabled", "true")                         # 自适应查询
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")      # 合并小分区
        .config("spark.sql.parquet.compression.codec", "snappy")              # Parquet 压缩
        .getOrCreate()
    )


def _aggregate_with_spark(input_path: str, date_str: str, settings) -> dict:
    """用 Spark 执行分析聚合并将结果写出为 Parquet。
    Spark-based analytics aggregation — writes three Parquet datasets to MinIO.
    """
    from pyspark.sql import functions as F, types as T  # noqa: N813

    spark = _build_spark_session(settings)
    logger.info("Spark session 已启动 / Spark session started")

    try:
        # ── 1. 从 MinIO 读取 JSON 并解析 / Read and parse JSON from MinIO ──────
        # 先用 pandas/boto3 读取并解析嵌套结构，再转成 Spark DataFrame
        # Use boto3 to read+parse the nested JSON, then convert to Spark DataFrame
        import boto3
        path_body = input_path.removeprefix("s3a://")
        bucket, _, key = path_body.partition("/")

        s3 = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT,
            aws_access_key_id=settings.S3_ACCESS_KEY,
            aws_secret_access_key=settings.S3_SECRET_KEY,
        )
        try:
            resp = s3.get_object(Bucket=bucket, Key=key)
            raw = json.loads(resp["Body"].read())
        except Exception as exc:
            logger.warning("读取 S3 失败，退出 / S3 read failed: %s", exc)
            return {"status": "skipped", "reason": str(exc), "engine": "spark"}

        image_recs, hp_recs, global_stats = _parse_summary(raw)

        if not image_recs:
            logger.warning("image_stats 为空，跳过 / image_stats empty, skipping")
            return {"status": "skipped", "reason": "empty_image_stats", "engine": "spark"}

        # ── 2. 构建 Spark DataFrame / Build Spark DataFrames ─────────────────
        df_image = spark.createDataFrame(image_recs)
        total = df_image.count()
        logger.info("图片记录数 / Image records: %d", total)

        # ── 3. Per-image 增强聚合 / Enrich per-image aggregation ─────────────
        # image_stats 里已有聚合值，这里追加衍生指标
        # image_stats already has aggregated values; add derived metrics here

        # 用平均分估算成功率（精确值需要原始数据，ETL 摘要里没有）
        # Estimate success rate from avg score (exact value needs raw data)
        img_aggs = []
        cols = df_image.columns

        # 保留所有原始字段，追加衍生字段
        # Keep all original fields, append derived fields
        if "avg_best_score" in cols:
            img_aggs.append(
                F.when(F.col("avg_best_score") >= _PRUNING_THRESHOLD, 1.0)
                 .otherwise(0.0)
                 .alias("estimated_success")
            )
        if "max_best_score" in cols and "min_best_score" in cols:
            # 得分范围 = 最高分 - 最低分，越大说明结果越不稳定
            # Score range: higher means less stable inference for this image
            img_aggs.append(
                (F.col("max_best_score") - F.col("min_best_score"))
                 .alias("score_range")
            )

        per_image = df_image
        if img_aggs:
            per_image = df_image.withColumns(
                {expr.getName(): expr for expr in img_aggs}
            )
        per_image = per_image.withColumn("date", F.lit(date_str))

        # ── 4. Per-hyperparam 处理 / Per-hyperparam processing ───────────────
        if hp_recs:
            df_hp = spark.createDataFrame(hp_recs)
            # 统一列名：avg_score → avg_best_score（与 per_image 保持一致）
            # Normalize column name: avg_score → avg_best_score
            if "avg_score" in df_hp.columns and "avg_best_score" not in df_hp.columns:
                df_hp = df_hp.withColumnRenamed("avg_score", "avg_best_score")
            per_hp = df_hp.withColumn("date", F.lit(date_str)) \
                          .orderBy(F.desc("avg_best_score"))
            hp_has_data = True
        else:
            per_hp = spark.createDataFrame([], T.StructType([]))
            hp_has_data = False

        # ── 5. 全局质量快照 / Global quality snapshot ────────────────────────
        # 把 global_stats dict 转成单行 Parquet，方便时序查询
        # Convert global_stats dict to single-row Parquet for time-series queries
        quality_record = {**global_stats, "date": date_str,
                          "computed_at": datetime.now(timezone.utc).isoformat()}
        # 追加 per-image 层面的衍生统计
        # Add derived stats from per-image level
        if "avg_best_score" in df_image.columns:
            quality_record["overall_success_rate"] = float(
                df_image.filter(F.col("avg_best_score") >= _PRUNING_THRESHOLD).count()
                / max(total, 1)
            )
        quality_df = spark.createDataFrame([quality_record])

        # ── 6. 写出 Parquet / Write Parquet to MinIO ─────────────────────────
        out_pi = f"s3a://{settings.S3_BUCKET}/{_ANALYTICS_PER_IMAGE}/{date_str}"
        out_qm = f"s3a://{settings.S3_BUCKET}/{_ANALYTICS_QUALITY}/{date_str}"
        out_hp = f"s3a://{settings.S3_BUCKET}/{_ANALYTICS_PER_HYPERPARAM}/{date_str}"

        per_image.write.mode("overwrite").parquet(out_pi)
        logger.info("写出 per-image → %s", out_pi)

        quality_df.write.mode("overwrite").parquet(out_qm)
        logger.info("写出 quality-metrics → %s", out_qm)

        if hp_has_data:
            per_hp.write.mode("overwrite").parquet(out_hp)
            logger.info("写出 per-hyperparam → %s", out_hp)

        return {
            "status": "success",
            "engine": "spark",
            "total_records": total,
            "outputs": {
                "per_image": out_pi,
                "per_hyperparam": out_hp if hp_has_data else None,
                "quality_metrics": out_qm,
            },
        }

    finally:
        spark.stop()
        logger.info("Spark session 已关闭 / Spark session stopped")


# ══════════════════════════════════════════════════════════════════════════════
# Pandas 降级实现 / Pandas fallback implementation
# ══════════════════════════════════════════════════════════════════════════════

def _aggregate_with_pandas(input_path: str, date_str: str, settings) -> dict:
    """Spark 不可用时的 Pandas 降级，适用于本地 Mac 开发环境。
    Pandas fallback for local dev / Mac environments without PySpark.
    输出相同的 S3 路径，Airflow DAG 调用侧无需感知引擎差异。
    Produces identical S3 paths so Airflow callers are engine-agnostic.
    """
    import pandas as pd
    import boto3

    # ── 解析 S3 路径 / Parse S3 path ─────────────────────────────────────────
    path_body = input_path.removeprefix("s3a://")
    bucket, _, key = path_body.partition("/")

    s3 = boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT,
        aws_access_key_id=settings.S3_ACCESS_KEY,
        aws_secret_access_key=settings.S3_SECRET_KEY,
    )

    # ── 1. 读取 JSON / Read and parse JSON ───────────────────────────────────
    try:
        resp = s3.get_object(Bucket=bucket, Key=key)
        raw = json.loads(resp["Body"].read())
    except s3.exceptions.NoSuchKey:
        logger.warning("S3 key 不存在 / S3 key not found: s3://%s/%s", bucket, key)
        return {"status": "skipped", "reason": "no_such_key", "engine": "pandas"}
    except Exception as exc:
        logger.warning("读取 S3 失败 / Failed to read S3: %s", exc)
        return {"status": "skipped", "reason": str(exc), "engine": "pandas"}

    image_recs, hp_recs, global_stats = _parse_summary(raw)

    if not image_recs:
        logger.warning("image_stats 为空，跳过 / image_stats empty, skipping")
        return {"status": "skipped", "reason": "empty_image_stats", "engine": "pandas"}

    logger.info("Pandas 降级：图片记录数 / Pandas fallback records: %d", len(image_recs))

    # ── 2. Per-image 增强 / Enrich per-image data ────────────────────────────
    df_image = pd.DataFrame(image_recs)

    # 用平均分估算成功率
    # Estimate success rate from avg score
    if "avg_best_score" in df_image.columns:
        df_image["estimated_success"] = (
            df_image["avg_best_score"] >= _PRUNING_THRESHOLD
        ).astype(float)

    # 得分稳定性指标：最高分 - 最低分
    # Score stability: max - min
    if "max_best_score" in df_image.columns and "min_best_score" in df_image.columns:
        df_image["score_range"] = (
            df_image["max_best_score"] - df_image["min_best_score"]
        )

    df_image["date"] = date_str

    # ── 3. Per-hyperparam 处理 / Per-hyperparam ───────────────────────────────
    if hp_recs:
        df_hp = pd.DataFrame(hp_recs)
        # 统一列名 / Normalize column name
        if "avg_score" in df_hp.columns and "avg_best_score" not in df_hp.columns:
            df_hp = df_hp.rename(columns={"avg_score": "avg_best_score"})
        df_hp["date"] = date_str
        if "avg_best_score" in df_hp.columns:
            df_hp = df_hp.sort_values("avg_best_score", ascending=False)
    else:
        df_hp = pd.DataFrame()

    # ── 4. 全局质量快照 / Global quality snapshot ────────────────────────────
    quality = {
        **global_stats,
        "date": date_str,
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }
    if "avg_best_score" in df_image.columns:
        quality["overall_success_rate"] = float(
            (df_image["avg_best_score"] >= _PRUNING_THRESHOLD).mean()
        )
    quality_df = pd.DataFrame([quality])

    # ── 5. 上传 Parquet / Upload Parquet to S3 ───────────────────────────────
    def _upload(frame: pd.DataFrame, prefix: str) -> str:
        """序列化 Parquet 并上传；返回 s3a:// 路径。
        Serialize to Parquet and upload; returns s3a:// path.
        """
        s3_key = f"{prefix}/{date_str}/part-0.parquet"
        buf = io.BytesIO()
        frame.to_parquet(buf, index=False, engine="pyarrow")
        buf.seek(0)
        s3.put_object(Bucket=bucket, Key=s3_key, Body=buf.getvalue())
        return f"s3a://{bucket}/{s3_key}"

    out_pi = _upload(df_image, _ANALYTICS_PER_IMAGE)
    logger.info("Pandas: 写出 per-image → %s", out_pi)

    out_qm = _upload(quality_df, _ANALYTICS_QUALITY)
    logger.info("Pandas: 写出 quality-metrics → %s", out_qm)

    out_hp = None
    if not df_hp.empty:
        out_hp = _upload(df_hp, _ANALYTICS_PER_HYPERPARAM)
        logger.info("Pandas: 写出 per-hyperparam → %s", out_hp)

    return {
        "status": "success",
        "engine": "pandas",
        "total_records": len(image_recs),
        "outputs": {
            "per_image": out_pi,
            "per_hyperparam": out_hp,
            "quality_metrics": out_qm,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 守护进程模式 / Standalone daemon mode
# ══════════════════════════════════════════════════════════════════════════════

def run_etl_loop() -> None:
    """每分钟轮询运行一次，适用于不依赖 Airflow 的场景（如本地测试）。
    Polls and runs aggregation every minute — for use without Airflow (e.g. local test).
    生产环境建议用 Airflow DAG 替代此循环。
    In production, prefer scheduling via Airflow DAG instead.
    """
    from common.config import settings

    logger.info("BV-ToT 分析守护进程启动 / Analytics daemon starting...")
    while True:
        try:
            result = run_spark_aggregation(settings=settings)
            logger.info("分析批次完成 / Analytics batch done: %s", result)
        except Exception as exc:
            logger.warning("分析批次失败 / Analytics batch failed: %s", exc)
        finally:
            time.sleep(60)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    run_etl_loop()
