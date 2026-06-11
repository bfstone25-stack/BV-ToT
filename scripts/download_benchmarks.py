"""
BV-ToT 基准数据集下载脚本 / Benchmark Download Script

用法 / Usage:
    # 下载全部 8 个数据集（各限 500 条，总 ~600MB）
    # Download all 8 datasets (500 samples each, ~600MB total)
    PYTHONPATH=. .venv/bin/python3 scripts/download_benchmarks.py

    # 只下载指定数据集 / Download specific datasets only
    PYTHONPATH=. .venv/bin/python3 scripts/download_benchmarks.py --datasets vqav2 gqa mathvista

    # 查看已下载状态 / Check download status
    PYTHONPATH=. .venv/bin/python3 scripts/download_benchmarks.py --list

    # 强制重新下载（覆盖已有数据）/ Force re-download (overwrite existing)
    PYTHONPATH=. .venv/bin/python3 scripts/download_benchmarks.py --datasets vqav2 --force

    # 自定义每个数据集的样本数上限 / Custom per-dataset sample cap
    PYTHONPATH=. .venv/bin/python3 scripts/download_benchmarks.py --datasets vqav2 --max-samples 100

所需依赖 / Required dependencies:
    pip install datasets pillow boto3
    （已在 requirements.txt 里，或手动安装 / already in requirements.txt, or install manually）
"""

import argparse
import logging
import os
import sys

# 确保项目根目录在 Python 路径里 / Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def _check_deps() -> bool:
    """
    检查必要依赖是否已安装，并给出安装提示。
    Check required dependencies and print install hints.
    """
    missing = []
    try:
        import datasets  # noqa: F401
    except ImportError:
        missing.append("datasets")

    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        missing.append("Pillow")

    try:
        import boto3  # noqa: F401
    except ImportError:
        missing.append("boto3")

    if missing:
        logger.error(
            "缺少依赖，请先安装 / Missing dependencies, install first:\n"
            "  pip install %s", " ".join(missing)
        )
        return False
    return True


def _cmd_list(settings) -> None:
    """打印已下载数据集状态表 / Print table of already-downloaded datasets."""
    from data_ops.datasets.downloader import list_downloaded
    rows = list_downloaded(settings=settings)

    print("\n已下载数据集状态 / Downloaded Dataset Status")
    print("=" * 65)
    print(f"{'数据集/Dataset':<15} {'完成/Done':<8} {'样本数/Samples':<15} {'完成时间/Finished At'}")
    print("-" * 65)
    for r in rows:
        done_mark = "✅" if r["completed"] else "⏳"
        print(f"{r['dataset']:<15} {done_mark:<8} {r['samples']:<15} {r['finished_at']}")
    print()


def _cmd_download(
    settings,
    datasets: list[str],
    max_samples: int | None,
    force: bool,
) -> None:
    """执行数据集下载 / Execute dataset download."""
    from data_ops.datasets.registry import REGISTRY, total_sample_budget
    from data_ops.datasets.downloader import download_all

    # 打印将要下载的摘要 / Print download plan
    print("\n== BV-ToT 基准数据集下载 / Benchmark Dataset Download ==")
    print(f"目标数据集 / Datasets : {datasets or 'all'}")
    print(f"每集样本上限 / Per-dataset cap : {max_samples or 'registry default'}")
    print(f"强制重下 / Force redownload : {force}")
    if max_samples is None:
        print(f"registry 总样本预算 / Total budget : {total_sample_budget()} samples ≈ 600 MB\n")

    results = download_all(
        settings=settings,
        datasets=datasets if datasets else None,
        force_redownload=force,
    )

    # 汇总打印 / Summary print
    print("\n== 下载结果 / Download Results ==")
    total_up = 0
    for name, r in results.items():
        status = r.get("status", "unknown")
        uploaded = r.get("uploaded", 0)
        total_up += uploaded
        path = r.get("s3_prefix", "—")
        err = r.get("error", "")
        if status in ("success", "already_complete"):
            print(f"  ✅  {name:<15}  {uploaded:>4} 条/samples  →  {path}")
        else:
            print(f"  ❌  {name:<15}  失败/failed  —  {err[:60]}")

    print(f"\n合计上传 / Total uploaded: {total_up} 个样本/samples")
    print(
        "MinIO 路径 / MinIO path: "
        f"s3://{settings.S3_BUCKET}/benchmarks/\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BV-ToT 基准数据集下载工具 / BV-ToT benchmark dataset downloader"
    )
    parser.add_argument(
        "--datasets", nargs="*", metavar="NAME",
        help=(
            "要下载的数据集名（空格分隔）；不填则下载全部。\n"
            "Dataset names to download (space-separated); omit to download all.\n"
            "可选 / Options: vqav2 gqa textcaps docvqa chartqa ai2d mathvista scienceqa"
        ),
    )
    parser.add_argument(
        "--max-samples", type=int, default=None, metavar="N",
        help=(
            "覆盖每个数据集的样本数上限（默认用 registry 里的值 500）。\n"
            "Override per-dataset sample cap (default: registry value 500)."
        ),
    )
    parser.add_argument(
        "--force", action="store_true",
        help="忽略已有进度，强制重新下载。/ Ignore existing progress, re-download.",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="列出 MinIO 里已下载数据集的状态。/ List download status in MinIO.",
    )
    args = parser.parse_args()

    # ── 依赖检查 / Dependency check ──────────────────────────────────────────
    if not _check_deps():
        sys.exit(1)

    # ── 加载配置（读 .env）/ Load config (reads .env) ─────────────────────────
    try:
        from common.config import settings
    except Exception as exc:
        logger.error("无法加载配置 / Cannot load config: %s", exc)
        sys.exit(1)

    if args.list:
        _cmd_list(settings)
        return

    _cmd_download(
        settings=settings,
        datasets=args.datasets or [],
        max_samples=args.max_samples,
        force=args.force,
    )


if __name__ == "__main__":
    main()
