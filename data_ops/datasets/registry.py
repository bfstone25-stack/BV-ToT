"""
BV-ToT 基准数据集注册表 / Benchmark Dataset Registry

职责 / Role:
    集中维护论文所用全部 8 个基准数据集的元数据，包括：
    Centrally maintains metadata for all 8 benchmark datasets used in the paper:
      - HuggingFace Hub 路径 / HuggingFace Hub path
      - 使用的 split 及样本上限（控制总大小 ≤ 1GB）
        Split to use and sample cap (keeps total size ≤ 1GB)
      - 各数据集的列名映射（不同数据集字段名不统一）
        Column-name mapping (field names differ across datasets)
      - 对应论文 Table 1/2 的 metric 类型
        Metric type matching paper Table 1/2

扩展方式 / How to extend:
    在 REGISTRY dict 里新增一个 key 即可；
    downloader.py 会自动发现并处理它。
    Just add a new key to the REGISTRY dict;
    downloader.py will discover and handle it automatically.

样本上限设计 / Sample-cap design:
    每个数据集限 500 条验证/测试样本：
    Each dataset capped at 500 val/test samples:
      500 samples × ~150 KB/image × 8 datasets ≈ 600 MB images
      + JSONL metadata ≈ 10 MB
      总计 / Total ≈ 600–700 MB < 1 GB
    要增加数据量时只需调高 max_samples，或将 max_samples 改为 None（全量）。
    To increase data volume, raise max_samples, or set it to None (full dataset).
"""

from typing import Optional

# ── 统一样本格式说明 / Unified sample format (stored in MinIO as JSONL) ────
# {
#   "sample_id":   "vqav2_val_000001",       # 全局唯一 ID / globally unique ID
#   "dataset":     "vqav2",                  # 数据集名 / dataset name
#   "image_id":    "benchmarks/vqav2/images/000001.jpg",  # MinIO key
#   "question":    "What color is the car?",
#   "answer":      "red",                    # 标准答案 / ground-truth answer
#   "answer_type": "other",                  # VQA 特有，其余数据集填 "open"
#   "split":       "validation",
#   "meta":        {}                        # 数据集专有额外字段
# }


# ── 注册表 / Registry ──────────────────────────────────────────────────────
# 每个条目的字段说明 / Field descriptions per entry:
#   hf_path        : HuggingFace Hub dataset repo ID
#   hf_split       : 要下载的 split / split to download
#   max_samples    : 本地存储的最大样本数（None = 全量）/ max samples to store
#   image_col      : 数据集里存图片的列名 / column name for image data
#   image_format   : "pil"（PIL.Image）| "url"（字符串 URL）| "bytes"（bytes）
#   question_col   : 问题列名 / column name for question
#   answer_col     : 答案列名 / column name for answer (ground truth)
#   answer_type    : 评测类型标签，用于区分 open/close-ended
#   extra_cols     : 需要额外保存到 meta 字段的列名列表
#   description    : 中英文说明

REGISTRY: dict[str, dict] = {

    # ── 1. VQA-v2 ─────────────────────────────────────────────────────────
    # 最常用的视觉问答基准，开放域图片问答。
    # Most widely used VQA benchmark, open-domain image QA.
    "vqav2": {
        "hf_path":      "lmms-lab/VQAv2",
        "hf_split":     "validation",
        "max_samples":  500,
        "image_col":    "image",           # PIL.Image 对象
        "image_format": "pil",
        "question_col": "question",
        "answer_col":   "multiple_choice_answer",
        "answer_type":  "open",
        "extra_cols":   ["question_type", "answer_type"],
        "description":  "VQA-v2 open-domain visual question answering / 开放域视觉问答",
    },

    # ── 2. GQA ────────────────────────────────────────────────────────────
    # 基于场景图的视觉推理，问题需要组合多步视觉推断。
    # Scene-graph-based visual reasoning requiring multi-step inference.
    "gqa": {
        "hf_path":      "lmms-lab/gqa",
        "hf_split":     "testdev",
        "max_samples":  500,
        "image_col":    "image",
        "image_format": "pil",
        "question_col": "question",
        "answer_col":   "answer",
        "answer_type":  "open",
        "extra_cols":   [],
        "description":  "GQA visual reasoning / 基于场景图的视觉推理",
    },

    # ── 3. TextCaps ───────────────────────────────────────────────────────
    # 图片中的文字（OCR）理解，需要同时理解视觉内容和文字内容。
    # OCR understanding — requires reading text embedded in images.
    "textcaps": {
        "hf_path":      "lmms-lab/TextCaps",
        "hf_split":     "val",
        "max_samples":  500,
        "image_col":    "image",
        "image_format": "pil",
        "question_col": "question",         # TextCaps 用描述任务，question 为固定句
        "answer_col":   "reference_strs",   # list of acceptable captions
        "answer_type":  "open",
        "extra_cols":   ["image_id"],
        "description":  "TextCaps OCR-based captioning / 图片内文字理解描述",
    },

    # ── 4. DocVQA ─────────────────────────────────────────────────────────
    # 文档图片问答，需要 OCR + 文档结构理解。
    # Document image QA — requires OCR + document layout understanding.
    "docvqa": {
        "hf_path":      "lmms-lab/DocVQA",
        "hf_split":     "validation",
        "max_samples":  500,
        "image_col":    "image",
        "image_format": "pil",
        "question_col": "question",
        "answer_col":   "answers",          # list of acceptable answers
        "answer_type":  "open",
        "extra_cols":   [],
        "description":  "DocVQA document understanding / 文档图片视觉问答",
    },

    # ── 5. ChartQA ────────────────────────────────────────────────────────
    # 图表（柱状图/折线图/饼图）的问答，测试数值推理能力。
    # Chart QA (bar/line/pie charts) — tests numerical reasoning ability.
    "chartqa": {
        "hf_path":      "lmms-lab/ChartQA",
        "hf_split":     "test",
        "max_samples":  500,
        "image_col":    "image",
        "image_format": "pil",
        "question_col": "question",
        "answer_col":   "label",            # str or list
        "answer_type":  "open",
        "extra_cols":   [],
        "description":  "ChartQA chart/diagram reasoning / 图表视觉问答",
    },

    # ── 6. AI2D ───────────────────────────────────────────────────────────
    # 科学示意图（生物/物理/地理）的选择题，测试图示理解。
    # Science diagram MCQ (biology/physics/geography) — tests diagram comprehension.
    "ai2d": {
        "hf_path":      "lmms-lab/ai2d",
        "hf_split":     "test",
        "max_samples":  500,
        "image_col":    "image",
        "image_format": "pil",
        "question_col": "question",
        "answer_col":   "answer",
        "answer_type":  "multiple_choice",
        "extra_cols":   ["options"],
        "description":  "AI2D science diagram QA / 科学示意图问答",
    },

    # ── 7. MathVista ──────────────────────────────────────────────────────
    # 带图数学推理，包含几何、统计图表、方程图示等。
    # Math reasoning with figures — geometry, stat charts, equation diagrams.
    "mathvista": {
        "hf_path":      "AI4Math/MathVista",
        "hf_split":     "testmini",
        "max_samples":  500,
        "image_col":    "image",
        "image_format": "pil",
        "question_col": "question",
        "answer_col":   "answer",
        "answer_type":  "open",
        "extra_cols":   ["question_type", "answer_type", "skill"],
        "description":  "MathVista math reasoning with figures / 带图数学推理",
    },

    # ── 8. ScienceQA ──────────────────────────────────────────────────────
    # 小学/初中科学多选题，部分题目含图，测试科学概念理解。
    # K-12 science MCQ; subset has images — tests scientific concept understanding.
    "scienceqa": {
        "hf_path":      "derek-thomas/ScienceQA",
        "hf_split":     "test",
        "max_samples":  500,
        "image_col":    "image",
        "image_format": "pil",
        "question_col": "question",
        "answer_col":   "answer",           # 0-indexed option number
        "answer_type":  "multiple_choice",
        "extra_cols":   ["choices", "subject", "topic", "category"],
        "description":  "ScienceQA science problems with images / 带图科学选择题",
    },
}


def get_dataset_names() -> list[str]:
    """返回所有已注册数据集名称 / Return all registered dataset names."""
    return list(REGISTRY.keys())


def get_entry(name: str) -> dict:
    """
    按名称取数据集配置条目，找不到时报清晰的错误。
    Get dataset config entry by name, with a clear error if not found.
    """
    if name not in REGISTRY:
        available = ", ".join(REGISTRY.keys())
        raise KeyError(
            f"Dataset '{name}' not in registry. "
            f"Available: {available}"
        )
    return REGISTRY[name]


def total_sample_budget() -> int:
    """返回所有数据集 max_samples 之和，便于估算总大小。
    Return sum of max_samples across all datasets for size estimation.
    """
    return sum(
        e["max_samples"] for e in REGISTRY.values() if e["max_samples"] is not None
    )
