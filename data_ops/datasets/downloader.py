"""
BV-ToT 基准数据集下载器 / Benchmark Dataset Downloader

职责 / Role:
    从 HuggingFace Hub 下载基准数据集，将图片和元数据上传到 MinIO，
    供 gateway 推理服务和 Airflow 评估 DAG 直接读取。
    Downloads benchmark datasets from HuggingFace Hub, uploads images and
    metadata to MinIO, so the gateway inference service and Airflow eval DAG
    can read them directly.

MinIO 存储结构 / MinIO storage layout:
    bvtot-lake/
      benchmarks/
        {dataset}/
          manifest.json          ← 下载进度（可断点续传）/ download progress (resumable)
          samples.jsonl          ← 每行一个样本的统一格式 / one sample per line, unified format
          images/
            {sample_id}.jpg      ← 对应图片 / corresponding image

调用方式 / How to use:
    from data_ops.datasets.downloader import download_dataset, download_all
    # 下载单个数据集 / Download one dataset:
    result = download_dataset("vqav2")
    # 下载全部（按 registry.py 的 max_samples 限制）:
    results = download_all()
"""

import io
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

import boto3
from botocore.client import Config

from data_ops.datasets.registry import REGISTRY, get_entry, get_dataset_names

logger = logging.getLogger(__name__)

# ── MinIO 路径前缀 / MinIO path prefix ──────────────────────────────────────
_BENCH_PREFIX = "benchmarks"


# ══════════════════════════════════════════════════════════════════════════════
# 内部工具 / Internal utilities
# ══════════════════════════════════════════════════════════════════════════════

def _s3_client(settings):
    """创建 boto3 S3 客户端，连接 MinIO。
    Create a boto3 S3 client connected to MinIO.
    """
    return boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT,
        aws_access_key_id=settings.S3_ACCESS_KEY,
        aws_secret_access_key=settings.S3_SECRET_KEY,
        config=Config(signature_version="s3v4"),
    )


def _ensure_bucket(s3, bucket: str) -> None:
    """如果 bucket 不存在则创建；幂等操作。
    Create bucket if it doesn't exist; idempotent.
    """
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:
        s3.create_bucket(Bucket=bucket)
        logger.info("创建 Bucket / Created bucket: %s", bucket)


def _load_manifest(s3, bucket: str, dataset: str) -> dict:
    """
    加载下载进度 manifest；不存在时返回空 dict。
    Load download progress manifest; returns empty dict if absent.
    manifest 记录已成功上传的 sample_id，用于断点续传。
    manifest records successfully uploaded sample_ids for resumable download.
    """
    key = f"{_BENCH_PREFIX}/{dataset}/manifest.json"
    try:
        resp = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(resp["Body"].read())
    except Exception:
        return {"dataset": dataset, "uploaded_ids": [], "completed": False}


def _save_manifest(s3, bucket: str, dataset: str, manifest: dict) -> None:
    """保存 manifest 到 MinIO。/ Save manifest to MinIO."""
    key = f"{_BENCH_PREFIX}/{dataset}/manifest.json"
    s3.put_object(
        Bucket=bucket, Key=key,
        Body=json.dumps(manifest, ensure_ascii=False, indent=2).encode(),
        ContentType="application/json",
    )


def _image_to_jpeg_bytes(img) -> bytes:
    """
    把 PIL.Image 转为 JPEG bytes。宽度超过 1024px 时等比缩小以控制文件大小。
    Convert PIL.Image to JPEG bytes. Downscale if width > 1024px to control file size.

    为什么限制 1024px / Why cap at 1024px:
        原图往往 2–5MB；JPEG 压缩 + 缩放后约 50–150KB，
        500 张 × 150KB ≈ 75MB/数据集，8 个数据集共 ≈ 600MB，安全低于 1GB 目标。
        Original images are often 2–5MB; after JPEG + resize ≈ 50–150KB,
        500 × 150KB ≈ 75MB/dataset, 8 datasets ≈ 600MB, safely below 1GB target.
    """
    from PIL import Image

    if not isinstance(img, Image.Image):
        # 有些数据集返回 dict{"bytes": ...} 或 bytes，统一转换
        # Some datasets return dict{"bytes": ...} or raw bytes — normalize
        if isinstance(img, dict) and "bytes" in img:
            img = Image.open(io.BytesIO(img["bytes"]))
        elif isinstance(img, bytes):
            img = Image.open(io.BytesIO(img))
        else:
            raise TypeError(f"不支持的图片类型 / Unsupported image type: {type(img)}")

    # RGB 转换（去掉透明通道，JPEG 不支持 RGBA）
    # Convert to RGB (remove alpha channel; JPEG doesn't support RGBA)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # 等比缩放：宽度超过 1024 时缩小
    # Proportional downscale when width exceeds 1024
    max_px = 1024
    if img.width > max_px:
        ratio = max_px / img.width
        new_h = int(img.height * ratio)
        img = img.resize((max_px, new_h), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _normalize_answer(answer, entry: dict) -> str:
    """
    将各数据集的答案字段统一为单个字符串。
    Normalize each dataset's answer field to a single string.

    - VQA-v2:   "multiple_choice_answer" → 直接是 str / already str
    - DocVQA:   "answers" → list，取第一个 / list, take first
    - TextCaps: "reference_strs" → list，取第一个 / list, take first
    - ChartQA:  "label" → str 或 list / str or list
    - AI2D/ScienceQA: int index → 取 choices[index]（在 download_dataset 里处理）
    """
    if answer is None:
        return ""
    if isinstance(answer, str):
        return answer.strip()
    if isinstance(answer, (list, tuple)) and len(answer) > 0:
        return str(answer[0]).strip()
    return str(answer).strip()


# ══════════════════════════════════════════════════════════════════════════════
# 主下载函数 / Main download function
# ══════════════════════════════════════════════════════════════════════════════

def download_dataset(
    name: str,
    settings=None,
    max_samples: Optional[int] = None,
    force_redownload: bool = False,
) -> dict:
    """
    下载一个基准数据集并上传到 MinIO。支持断点续传。
    Download one benchmark dataset and upload it to MinIO. Supports resume.

    Args:
        name:             registry.py 里的数据集名 / dataset name from registry.py
        settings:         配置对象；不传则从 common.config 导入
                          Config object; auto-imported from common.config if None
        max_samples:      覆盖 registry 里的上限；None 时使用 registry 默认值
                          Override registry cap; uses registry default if None
        force_redownload: 忽略 manifest，强制重新下载所有样本
                          Ignore manifest, force re-download all samples

    Returns:
        dict: status, dataset, uploaded, skipped, failed, s3_prefix
    """
    if settings is None:
        from common.config import settings as _s
        settings = _s

    entry = get_entry(name)
    cap = max_samples if max_samples is not None else entry["max_samples"]

    logger.info("开始下载数据集 / Starting dataset download: %s  cap=%s", name, cap)

    s3 = _s3_client(settings)
    _ensure_bucket(s3, settings.S3_BUCKET)

    # 加载断点续传 manifest / Load resume manifest
    manifest = _load_manifest(s3, settings.S3_BUCKET, name)
    if force_redownload:
        manifest = {"dataset": name, "uploaded_ids": [], "completed": False}

    if manifest.get("completed") and not force_redownload:
        logger.info("%s 已完成下载，跳过 / %s already downloaded, skipping", name, name)
        return {"status": "already_complete", "dataset": name}

    uploaded_set = set(manifest.get("uploaded_ids", []))

    # ── 从 HuggingFace 加载数据集 / Load dataset from HuggingFace ──────────
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "请先安装 huggingface datasets 库 / "
            "Install the HuggingFace datasets library first:\n"
            "  pip install datasets"
        )

    logger.info(
        "从 HuggingFace 加载 / Loading from HuggingFace: %s  split=%s",
        entry["hf_path"], entry["hf_split"],
    )
    try:
        # streaming=True 避免把整个数据集下到本地磁盘
        # streaming=True avoids downloading the full dataset to local disk
        hf_ds = load_dataset(
            entry["hf_path"],
            split=entry["hf_split"],
            streaming=True,
            trust_remote_code=True,
        )
    except Exception as exc:
        logger.error(
            "加载 HuggingFace 数据集失败 / Failed to load HuggingFace dataset %s: %s",
            name, exc,
        )
        return {"status": "hf_load_failed", "dataset": name, "error": str(exc)}

    # ── 遍历并上传 / Iterate and upload ─────────────────────────────────────
    uploaded, skipped, failed = 0, 0, 0
    samples_jsonl_lines = []
    s3_prefix = f"{_BENCH_PREFIX}/{name}"

    for idx, row in enumerate(hf_ds):
        if cap is not None and (uploaded + len(uploaded_set)) >= cap:
            break

        sample_id = f"{name}_{entry['hf_split']}_{idx:06d}"

        # 断点续传：已上传的跳过 / Resume: skip already-uploaded samples
        if sample_id in uploaded_set:
            skipped += 1
            continue

        try:
            # ── 处理图片 / Process image ──────────────────────────────────
            img_raw = row.get(entry["image_col"])

            # ScienceQA 等数据集部分样本没有图片，跳过这些样本
            # ScienceQA and similar datasets have image-free samples — skip them
            if img_raw is None:
                skipped += 1
                continue

            img_bytes = _image_to_jpeg_bytes(img_raw)

            # 上传图片到 MinIO / Upload image to MinIO
            img_key = f"{s3_prefix}/images/{sample_id}.jpg"
            s3.put_object(
                Bucket=settings.S3_BUCKET,
                Key=img_key,
                Body=img_bytes,
                ContentType="image/jpeg",
            )

            # ── 处理答案 / Process answer ─────────────────────────────────
            raw_answer = row.get(entry["answer_col"], "")

            # 选择题：ScienceQA / AI2D 的答案是选项索引，转成选项文字
            # MCQ: ScienceQA/AI2D answers are option indices, convert to text
            if entry["answer_type"] == "multiple_choice":
                choices = row.get("choices") or row.get("options") or []
                if isinstance(raw_answer, int) and choices:
                    raw_answer = choices[raw_answer] if raw_answer < len(choices) else str(raw_answer)

            answer_str = _normalize_answer(raw_answer, entry)

            # ── 构建统一格式样本 / Build unified-format sample ────────────
            sample = {
                "sample_id":   sample_id,
                "dataset":     name,
                "image_id":    img_key,   # 与 SearchState.image_id 对应
                "question":    str(row.get(entry["question_col"], "")).strip(),
                "answer":      answer_str,
                "answer_type": entry["answer_type"],
                "split":       entry["hf_split"],
                "meta": {                 # 额外字段备用 / extra fields for future use
                    col: row.get(col)
                    for col in entry.get("extra_cols", [])
                    if row.get(col) is not None
                },
            }

            samples_jsonl_lines.append(json.dumps(sample, ensure_ascii=False))
            uploaded_set.add(sample_id)
            uploaded += 1

            # 每 50 条写一次 manifest + JSONL，实现真正的断点续传
            # Write manifest + JSONL every 50 samples for true resume support
            if uploaded % 50 == 0:
                _flush_progress(
                    s3, settings.S3_BUCKET, name, manifest,
                    uploaded_set, samples_jsonl_lines
                )
                samples_jsonl_lines = []
                logger.info(
                    "[%s] 进度 / Progress: %d 上传 / uploaded, %d 跳过 / skipped, %d 失败 / failed",
                    name, uploaded, skipped, failed,
                )

        except Exception as exc:
            logger.warning("[%s] 样本 %s 失败 / sample %s failed: %s", name, sample_id, sample_id, exc)
            failed += 1

    # ── 最终写入 / Final flush ───────────────────────────────────────────────
    manifest["completed"] = True
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["total_uploaded"] = len(uploaded_set)
    _flush_progress(
        s3, settings.S3_BUCKET, name, manifest,
        uploaded_set, samples_jsonl_lines
    )

    result = {
        "status":    "success",
        "dataset":   name,
        "uploaded":  uploaded,
        "skipped":   skipped,
        "failed":    failed,
        "s3_prefix": f"s3://{settings.S3_BUCKET}/{s3_prefix}",
    }
    logger.info("数据集下载完成 / Dataset download complete: %s", result)
    return result


def _flush_progress(
    s3, bucket: str, dataset: str,
    manifest: dict, uploaded_set: set, new_jsonl_lines: list,
) -> None:
    """
    把新增样本 append 写入 JSONL，并更新 manifest。
    Append new samples to JSONL and update manifest.

    为什么 JSONL 而不是 JSON array：每次 append 一行，不需要读全文件再重写，
    对大文件（万条样本）更高效。
    Why JSONL instead of JSON array: append one line at a time without
    reading the full file, more efficient for large datasets (10k+ samples).
    """
    # ── 追加写入 JSONL / Append to JSONL ──────────────────────────────────
    if new_jsonl_lines:
        jsonl_key = f"{_BENCH_PREFIX}/{dataset}/samples.jsonl"
        new_content = "\n".join(new_jsonl_lines) + "\n"

        # 尝试 append：先读已有内容再写（MinIO 不支持原生 append）
        # Simulate append: read existing content then rewrite
        # （对 500 条样本文件很小，可以接受；大规模时可改为分片文件）
        # (Acceptable for 500-sample files; for large scale, use sharded files)
        try:
            existing_resp = s3.get_object(Bucket=bucket, Key=jsonl_key)
            existing = existing_resp["Body"].read().decode()
        except Exception:
            existing = ""

        s3.put_object(
            Bucket=bucket, Key=jsonl_key,
            Body=(existing + new_content).encode(),
            ContentType="application/x-ndjson",
        )

    # ── 更新 manifest / Update manifest ───────────────────────────────────
    manifest["uploaded_ids"] = list(uploaded_set)
    manifest["last_updated"] = datetime.now(timezone.utc).isoformat()
    _save_manifest(s3, bucket, dataset, manifest)


# ══════════════════════════════════════════════════════════════════════════════
# 批量下载入口 / Batch download entry point
# ══════════════════════════════════════════════════════════════════════════════

def download_all(
    settings=None,
    datasets: Optional[list[str]] = None,
    force_redownload: bool = False,
) -> dict[str, dict]:
    """
    按顺序下载全部（或指定的）数据集。
    Download all (or specified) datasets sequentially.

    Args:
        datasets:         要下载的数据集名列表；None 时下载全部
                          List of dataset names to download; None means all
        force_redownload: 传给每个 download_dataset 调用

    Returns:
        dict: {dataset_name: result_dict}
    """
    if settings is None:
        from common.config import settings as _s
        settings = _s

    targets = datasets if datasets is not None else get_dataset_names()
    results = {}

    logger.info(
        "开始批量下载 / Starting batch download: %d 个数据集 / datasets: %s",
        len(targets), targets,
    )

    for name in targets:
        t0 = time.time()
        try:
            results[name] = download_dataset(
                name, settings=settings, force_redownload=force_redownload
            )
        except Exception as exc:
            logger.error("数据集 %s 下载失败 / Dataset %s download failed: %s", name, name, exc)
            results[name] = {"status": "error", "dataset": name, "error": str(exc)}
        elapsed = time.time() - t0
        logger.info("[%s] 耗时 / Elapsed: %.1fs", name, elapsed)

    # ── 汇总报告 / Summary report ────────────────────────────────────────────
    ok = [n for n, r in results.items() if r.get("status") in ("success", "already_complete")]
    fail = [n for n, r in results.items() if r.get("status") not in ("success", "already_complete")]
    logger.info(
        "批量下载完成 / Batch download done — 成功 / success: %s  失败 / failed: %s",
        ok, fail,
    )
    return results


def list_downloaded(settings=None) -> list[dict]:
    """
    列出 MinIO 里已下载完成的数据集及其样本数。
    List datasets already downloaded in MinIO with their sample counts.
    """
    if settings is None:
        from common.config import settings as _s
        settings = _s

    s3 = _s3_client(settings)
    results = []

    for name in get_dataset_names():
        manifest = _load_manifest(s3, settings.S3_BUCKET, name)
        results.append({
            "dataset":   name,
            "completed": manifest.get("completed", False),
            "samples":   len(manifest.get("uploaded_ids", [])),
            "finished_at": manifest.get("finished_at", "—"),
        })

    return results
