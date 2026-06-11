"""
BV-ToT Inference Engine — model backends for the gRPC worker
BV-ToT 推理引擎——gRPC worker 的模型后端实现

Two backends are available, selected via USE_VLLM env var:
通过环境变量 USE_VLLM 选择两种后端：

  InferenceEngine (USE_VLLM=false):
    Loads LLaVA model weights directly into this process using HuggingFace
    Transformers. Good for single-machine development and debugging.
    直接在本进程内加载 LLaVA 模型权重（HuggingFace Transformers）。
    适合单机开发调试，不需要额外启动 vLLM 服务。

  VLLMInferenceEngine (USE_VLLM=true):
    Forwards all inference requests to an external vLLM HTTP server.
    The worker process itself holds no model weights (stateless).
    把所有推理请求转发给外部 vLLM HTTP 服务。
    Worker 进程本身不持有模型权重（无状态）。
    Benefits / 好处:
      - PagedAttention: all ToT branches share KV Cache → less VRAM
        PagedAttention：所有推理分支共享 KV Cache → 显存占用更少
      - Horizontal scaling: add more worker pods without duplicating GPU memory
        水平扩展：增加 worker pod 时不会重复占用 GPU 显存
      - Cloud-ready: works on GCP Vertex AI or any OpenAI-compatible endpoint
        适合云端：兼容 GCP Vertex AI 或任何 OpenAI 兼容接口

Image resolution order (both backends) / 图片加载顺序（两个后端相同）：
  1. /images/<image_id>        host-mounted folder / 宿主机挂载目录
  2. <image_id> as local path  absolute or relative path / 本地绝对或相对路径
  3. MinIO / S3 / GCS          S3-compatible object storage / 对象存储
"""
import base64
import io
import logging
import os
from typing import Tuple

import boto3
import requests
import torch
from botocore.config import Config
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    LlavaForConditionalGeneration,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# InferenceEngine — local HuggingFace Transformers backend
# InferenceEngine — 本地 HuggingFace Transformers 推理后端
# ═══════════════════════════════════════════════════════════════════════════════

class InferenceEngine:
    """
    Runs LLaVA inference directly in this process using HuggingFace Transformers.
    直接在本进程内用 HuggingFace Transformers 运行 LLaVA 推理。

    Model is loaded once at startup via onlineload().
    模型在启动时通过 onlineload() 加载一次，后续复用。
    """

    def __init__(self) -> None:
        # HuggingFace Hub model ID — change this to use a different LLaVA variant
        # HuggingFace Hub 上的模型 ID，换成其他 LLaVA 变体时只需改这一行
        self.model_name = "llava-hf/llava-1.5-7b-hf"
        self.model = None
        self.tokenizer = None
        self.processor = None

        # S3/MinIO credentials — read from env vars set by docker-compose
        # S3/MinIO 密钥——从 docker-compose 注入的环境变量读取
        self.s3_endpoint = os.environ.get("S3_ENDPOINT", "http://minio:9000")
        self.s3_bucket = os.environ.get("S3_BUCKET", "bvtot-lake")
        self.s3_access_key = os.environ.get("S3_ACCESS_KEY", "")
        self.s3_secret_key = os.environ.get("S3_SECRET_KEY", "")

        # boto3 S3 client — works with MinIO, AWS S3, and GCS (via HMAC keys)
        # boto3 S3 客户端——兼容 MinIO、AWS S3 和 GCS（用 HMAC 密钥时）
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=self.s3_endpoint,
            aws_access_key_id=self.s3_access_key,
            aws_secret_access_key=self.s3_secret_key,
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )
        logger.info(
            "InferenceEngine S3 configured / S3 配置完成: endpoint=%s bucket=%s",
            self.s3_endpoint, self.s3_bucket,
        )

    # ── Model loading / 模型加载 ──────────────────────────────────────────────

    def onlineload(self) -> None:
        """
        Download and load LLaVA in fp16 on available GPU(s).
        下载并以 fp16 精度加载 LLaVA 到可用的 GPU 上。

        device_map="auto" lets HuggingFace Accelerate automatically split the
        model across multiple GPUs if available.
        device_map="auto" 让 Accelerate 自动把模型分布到多块 GPU（如有）。
        """
        logger.info(
            "Loading LLaVA model / 加载 LLaVA 模型: %s", self.model_name
        )

        if torch.cuda.is_available():
            logger.info(
                "GPU detected / 检测到 GPU: %s", torch.cuda.get_device_name(0)
            )
        else:
            logger.warning("No CUDA GPU found, running on CPU / 未检测到 CUDA GPU，将在 CPU 上运行")

        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_name,
            device_map="auto",        # Spread across GPUs automatically / 自动分布到多 GPU
            torch_dtype=torch.float16, # Half precision saves ~50% VRAM / 半精度节省约 50% 显存
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        logger.info("LLaVA model loaded successfully / LLaVA 模型加载成功")

    # ── Image loading / 图片加载 ──────────────────────────────────────────────

    @staticmethod
    def _parse_s3_uri(uri: str) -> Tuple[str, str]:
        """Parse s3://bucket/key or minio://bucket/key into (bucket, key).
        解析 s3://bucket/key 或 minio://bucket/key 格式的 URI，返回 (bucket, key)。"""
        if "://" not in uri:
            raise ValueError(f"Invalid S3 URI: {uri}")
        _, rest = uri.split("://", 1)
        if "/" not in rest:
            raise ValueError(f"Invalid S3 URI (missing key): {uri}")
        bucket, key = rest.split("/", 1)
        return bucket, key

    def load_image(self, image_id: str) -> Image.Image:
        """
        Resolve image_id to a PIL Image using the three-step priority order:
        按三步优先级顺序把 image_id 解析为 PIL Image：

        1. /images/<image_id>  — host-mounted directory / 宿主机挂载目录
        2. <image_id>          — local file path / 本地文件路径
        3. MinIO / S3 / GCS    — object storage / 对象存储
        """
        # 1. Host-mounted image folder (Docker volume mount)
        # 宿主机挂载的图片目录（Docker volume 挂载）
        local_path = os.path.join("/images", image_id)
        if os.path.exists(local_path):
            logger.info("Loading from host mount / 从宿主机挂载目录加载: %s", local_path)
            return Image.open(local_path).convert("RGB")

        # 2. Absolute or relative file path
        # 绝对路径或相对路径的本地文件
        if os.path.exists(image_id):
            logger.info("Loading from local path / 从本地路径加载: %s", image_id)
            return Image.open(image_id).convert("RGB")

        # 3. Object storage (MinIO / S3 / GCS)
        # 对象存储（MinIO / S3 / GCS）
        if image_id.startswith("s3://") or image_id.startswith("minio://"):
            bucket, key = self._parse_s3_uri(image_id)
        else:
            bucket, key = self.s3_bucket, image_id

        logger.info(
            "Fetching from object storage / 从对象存储下载: bucket=%s key=%s", bucket, key
        )
        obj = self.s3_client.get_object(Bucket=bucket, Key=key)
        return Image.open(io.BytesIO(obj["Body"].read())).convert("RGB")

    # ── Inference methods / 推理方法 ──────────────────────────────────────────

    def _generate(self, img: Image.Image, prompt: str, max_tokens: int = 128,
                  temperature: float = 0.6) -> str:
        """
        Shared LLaVA generation helper used by all four inference methods.
        四个推理方法共用的 LLaVA 生成辅助函数。
        """
        inputs = self.processor(
            images=img,
            text=prompt,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

    def predict(self, image_id: str, prompt: str) -> str:
        """
        Generate a candidate reasoning answer for the given image and prompt.
        根据图片和提示词生成一条候选推理答案（ToT Generate 步骤）。
        """
        img = self.load_image(image_id)
        return self._generate(img, prompt, max_tokens=128, temperature=0.6)

    def _verify_vision(self, image_id: str, hypothesis: str) -> str:
        """
        Vv: Ask the model whether the hypothesis is visually supported.
        Vv 视觉验证：让模型判断假设是否有图像依据，回答 yes/no 并解释。
        """
        img = self.load_image(image_id)
        prompt = (
            "USER: <image>\n"
            f"Please check whether the hypothesis '{hypothesis}' "
            "is visually supported. Answer yes or no and explain.\nASSISTANT:"
        )
        return self._generate(img, prompt, max_tokens=128, temperature=0.2)

    def _verify_text_vision(self, image_id: str, text: str) -> str:
        """
        Vt: Ask the model whether all entities in the text appear in the image.
        Vt 文本视觉覆盖验证：让模型检查文本中每个实体是否都出现在图片里。
        """
        img = self.load_image(image_id)
        prompt = (
            "USER: <image>\n"
            f"Analyze the following statement: '{text}' "
            "Extract statement entities. Verify whether each entity is covered "
            "by the image. Answer yes or no and explain.\nASSISTANT:"
        )
        return self._generate(img, prompt, max_tokens=128, temperature=0.2)

    def _verify_logic(self, context: str, hypothesis: str) -> str:
        """
        Vl: Ask the model whether the hypothesis contradicts the reasoning history.
        Vl 逻辑一致性验证：让模型判断新假设是否与之前的推理历史存在矛盾。

        This is text-only (no image) — uses processor in text-only mode.
        这是纯文本推理（无需图片）——用 processor 的纯文本模式。
        """
        prompt = (
            "USER:\n"
            f"text1: ({context})\n\n"
            f"text2: ({hypothesis})\n\n"
            "Compare whether there are contradictions in the expressions of the "
            "two texts. Answer 'Contradiction' or 'Consistent'.\nASSISTANT:"
        )
        inputs = self.processor(
            text=prompt,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.2,
                do_sample=True,
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True)


# ═══════════════════════════════════════════════════════════════════════════════
# VLLMInferenceEngine — HTTP-based vLLM backend (recommended for production)
# VLLMInferenceEngine — 基于 HTTP 的 vLLM 后端（生产环境推荐）
# ═══════════════════════════════════════════════════════════════════════════════

class VLLMInferenceEngine:
    """
    Delegates all inference to an external vLLM server via its
    OpenAI-compatible HTTP API (/v1/chat/completions).
    通过外部 vLLM 服务的 OpenAI 兼容 HTTP API 完成所有推理请求。

    The worker process itself holds no model weights — it is stateless.
    Worker 进程本身不持有任何模型权重，完全无状态。

    This engine is also compatible with:
    这个引擎也兼容以下服务：
      - Ollama (local, OpenAI-compatible)         / 本地 Ollama
      - GCP Vertex AI with OpenAI-compatible mode / GCP Vertex AI OpenAI 兼容模式
      - Any OpenAI-compatible inference endpoint  / 任何 OpenAI 兼容的推理接口
    """

    def __init__(self) -> None:
        # Read endpoint and model from env vars set by docker-compose
        # 从 docker-compose 注入的环境变量读取接口地址和模型名
        self.endpoint = os.environ.get("VLLM_ENDPOINT", "http://vllm-server:8080")
        self.model = os.environ.get("VLLM_MODEL", "llava-hf/llava-1.5-7b-hf")

        # S3/MinIO credentials — same as InferenceEngine
        # S3/MinIO 密钥——与 InferenceEngine 相同
        self.s3_endpoint = os.environ.get("S3_ENDPOINT", "http://minio:9000")
        self.s3_bucket = os.environ.get("S3_BUCKET", "bvtot-lake")
        self.s3_access_key = os.environ.get("S3_ACCESS_KEY", "")
        self.s3_secret_key = os.environ.get("S3_SECRET_KEY", "")

        self.s3_client = boto3.client(
            "s3",
            endpoint_url=self.s3_endpoint,
            aws_access_key_id=self.s3_access_key,
            aws_secret_access_key=self.s3_secret_key,
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )
        logger.info(
            "VLLMInferenceEngine ready / vLLM 推理引擎就绪: endpoint=%s model=%s",
            self.endpoint, self.model,
        )

    # ── Image loading / 图片加载 ──────────────────────────────────────────────

    def load_image(self, image_id: str) -> Image.Image:
        """
        Same three-step resolution as InferenceEngine.load_image().
        与 InferenceEngine 相同的三步图片加载顺序。
        """
        # 1. Host-mounted directory / 宿主机挂载目录
        local_path = os.path.join("/images", image_id)
        if os.path.exists(local_path):
            return Image.open(local_path).convert("RGB")

        # 2. Local file path / 本地文件路径
        if os.path.exists(image_id):
            return Image.open(image_id).convert("RGB")

        # 3. Object storage / 对象存储
        if image_id.startswith("s3://") or image_id.startswith("minio://"):
            _, rest = image_id.split("://", 1)
            bucket, key = rest.split("/", 1)
        else:
            bucket, key = self.s3_bucket, image_id

        obj = self.s3_client.get_object(Bucket=bucket, Key=key)
        return Image.open(io.BytesIO(obj["Body"].read())).convert("RGB")

    # ── Internal helpers / 内部辅助方法 ──────────────────────────────────────

    @staticmethod
    def _image_to_b64(img: Image.Image) -> str:
        """Encode a PIL Image to a base64 JPEG string for embedding in JSON.
        把 PIL Image 编码成 base64 JPEG 字符串，用于嵌入 JSON 请求体。"""
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode()

    def _vision_messages(self, img: Image.Image, text: str) -> list:
        """
        Build an OpenAI-compatible multimodal message with image + text.
        构建包含图片和文本的 OpenAI 兼容格式多模态消息。

        The image is base64-encoded and embedded as a data URL so no separate
        upload step is needed.
        图片用 base64 编码嵌入 data URL，不需要单独上传。
        """
        b64 = self._image_to_b64(img)
        return [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": text},
        ]}]

    def _chat(self, messages: list, max_tokens: int = 128,
              temperature: float = 0.6) -> str:
        """
        POST to vLLM's /v1/chat/completions endpoint and return the text reply.
        向 vLLM 的 /v1/chat/completions 发送请求，返回文本回复。

        timeout=120s: set long enough for GPU inference on large images.
        timeout=120s：留足 GPU 推理大图时所需的时间。
        """
        resp = requests.post(
            f"{self.endpoint}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    # ── Public inference methods / 公共推理方法 ───────────────────────────────

    def predict(self, image_id: str, prompt: str) -> str:
        """
        Generate a candidate reasoning answer (ToT Generate step).
        生成候选推理答案（ToT Generate 步骤）。
        """
        img = self.load_image(image_id)
        return self._chat(self._vision_messages(img, prompt), temperature=0.6)

    def _verify_vision(self, image_id: str, hypothesis: str) -> str:
        """Vv: Visual hypothesis check via vLLM.
        Vv 视觉假设验证（通过 vLLM）。"""
        img = self.load_image(image_id)
        text = (
            f"Please check whether the hypothesis '{hypothesis}' "
            "is visually supported. Answer yes or no and explain."
        )
        return self._chat(self._vision_messages(img, text), temperature=0.2)

    def _verify_text_vision(self, image_id: str, text: str) -> str:
        """Vt: Text-vision entity coverage check via vLLM.
        Vt 文本视觉覆盖验证（通过 vLLM）。"""
        img = self.load_image(image_id)
        prompt = (
            f"Analyze the following statement: '{text}'. "
            "Extract statement entities. Verify whether each entity is covered "
            "by the image. Answer yes or no and explain."
        )
        return self._chat(self._vision_messages(img, prompt), temperature=0.2)

    def _verify_logic(self, context: str, hypothesis: str) -> str:
        """Vl: Logical consistency check (text-only, no image) via vLLM.
        Vl 逻辑一致性验证（纯文本，无需图片，通过 vLLM）。"""
        messages = [{"role": "user", "content": (
            f"text1: ({context})\n\n"
            f"text2: ({hypothesis})\n\n"
            "Compare whether there are contradictions in the expressions of the "
            "two texts. Answer 'Contradiction' or 'Consistent'."
        )}]
        return self._chat(messages, temperature=0.2)
