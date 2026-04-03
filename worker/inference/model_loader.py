import io
import os

from torchgen.native_function_generation import self_to_out_signature

# 设置镜像源（解决网络问题）
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内镜像
# os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '1200'  # 增加超时
# os.environ['HF_HUB_MAX_RETRIES'] = '10'  # 增加重试
import logging
from typing import Tuple
import boto3
from botocore.config import Config
from PIL import Image
import re
import torch
from transformers import (
    LlavaForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
    CLIPProcessor,
    CLIPModel,
)

logger = logging.getLogger(__name__)

class InferenceEngine:
    """
    Cluster-ready multimodal LLaVA engine.

    - Loads model in 4-bit on available GPU(s)
    - Fetches images from MinIO/S3 (shared object store)
    - Still supports local paths for debugging
    """

    def __init__(self) -> None:
        # self.model_name = "llava-hf/llava-1.5-7b-hf"
        self.model_name = "llava-hf/llava-1.5-7b-hf"
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.model_path="D:/BV-TOT-KH/app/models/tinyllava-v1.0-1.1b-hf/models--YouLiXiya--tinyllava-v1.0-1.1b-hf/snapshots/da5683da67196c90cf7143b7e364236d3c4b0365"


        # MinIO / S3 configuration (cluster-friendly)
        self.s3_endpoint = os.environ.get("S3_ENDPOINT", "http://minio:9000")
        self.s3_bucket = os.environ.get("S3_BUCKET", "bvtot-lake")
        self.s3_access_key = os.environ.get("S3_ACCESS_KEY", "minioadmin")
        self.s3_secret_key = os.environ.get("S3_SECRET_KEY", "minioadmin")

        self.s3_client = boto3.client(
            "s3",
            endpoint_url=self.s3_endpoint,
            aws_access_key_id=self.s3_access_key,
            aws_secret_access_key=self.s3_secret_key,
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )

        logger.info(
            "InferenceEngine S3 configured: endpoint=%s bucket=%s",
            self.s3_endpoint,
            self.s3_bucket,
        )

    # ------------------------------------------------------------------ #
    # Model loading
    # 从huggingface上下载模型
    # ------------------------------------------------------------------ #
    #下载模型
    # def download(self) -> None:
    #     """Load LLaVA model + tokenizer + processor in 4-bit."""
    #     local_model_path = "D:/BV-TOT-KH/app/models"
    #     # 2. 创建目录
    #     os.makedirs(local_model_path, exist_ok=True)
    #     logger.info("Loading LLaVA model %s in 4-bit...", self.model_name)
    #
    #     self.model = LlavaForConditionalGeneration.from_pretrained(
    #         self.model_name,
    #         cache_dir=local_model_path,  # 下载到指定目录！
    #         load_in_4bit=True,
    #         torch_dtype=torch.float16,
    #         device_map="auto",
    #     )
    #     self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,cache_dir=local_model_path) #文本编码
    #     self.processor = AutoProcessor.from_pretrained(self.model_name,cache_dir=local_model_path) #图像编码
    #
    #     logger.info("LLaVA model, tokenizer, and processor loaded successfully.")
    # def localload(self) -> None:
    #     """Load LLaVA model in 4-bit on CPU"""
    #     logger.info("Loading LLaVA model %s in 4-bit on CPU...", self.model_name)
    #     # 重要：强制使用CPU
    #     import torch
    #     from transformers import BitsAndBytesConfig
    #     # 检查GPU可用性
    #     if not torch.cuda.is_available():
    #         logger.warning("CUDA not available, falling back to CPU")
    #         device_map = None
    #         torch_dtype = torch.float32
    #     else:
    #         device_map = "auto"  # 自动分配到GPU
    #         torch_dtype = torch.float16  # GPU使用半精度节省显存
    #         logger.info(f"GPU available: {torch.cuda.get_device_name(0)}")
    #     # 4-bit量化配置（CPU也需要这个）
    #     quantization_config = BitsAndBytesConfig(
    #         load_in_4bit=True,
    #         bnb_4bit_compute_dtype=torch.float16,  # CPU会用float32，这里保留不影响
    #         bnb_4bit_quant_type="nf4",
    #         bnb_4bit_use_double_quant=True,
    #     )
    #     # # 从本地加载模型，强制CPU
    #     # self.model = LlavaForConditionalGeneration.from_pretrained(
    #     #     self.model_path,  # 你的本地模型路径
    #     #     quantization_config=quantization_config,
    #     #     device_map=None,  # 不自动分配
    #     #     torch_dtype=torch.float32,  # CPU用float32
    #     #     local_files_only=True,  # 只读本地
    #     # )
    #
    #     self.model = LlavaForConditionalGeneration.from_pretrained(
    #         self.model_path,
    #         quantization_config=quantization_config,
    #         device_map=device_map,  # 自动分配到GPU
    #         torch_dtype=torch_dtype,
    #         local_files_only=True,
    #     )
    #
    #     # 强制移到CPU
    #     # self.model = self.model.to("cpu")
    #     self.model.eval()  # 推理模式
    #     # 加载tokenizer和processor（也在CPU）
    #     self.tokenizer = AutoTokenizer.from_pretrained(
    #         self.model_path,
    #         local_files_only=True
    #     )
    #     self.processor = AutoProcessor.from_pretrained(
    #         self.model_path,
    #         local_files_only=True
    #     )
    #     if self.processor.patch_size is None:
    #         # 根据模型类型设置，常见值为 14
    #         logger.info("self.processor.patch_size为空")
    #         self.processor.patch_size = self.model.config.vision_config.patch_size
    #     logger.info("LLaVA model loaded on GPU successfully.")

    def onlineload(self) -> None:
        """Load LLaVA model in 4-bit on GPU"""
        logger.info("Loading LLaVA model %s in 4-bit on GPU...", self.model_name)
        # 检查GPU可用性
        if torch.cuda.is_available():
            logger.warning("CUDA available")

        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_name,
            device_map='auto',  # 自动分配到GPU
            torch_dtype=torch.float16,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        # if self.processor.patch_size is None:
        #     # 根据模型类型设置，常见值为 14
        #     logger.info("self.processor.patch_size为空")
        #     self.processor.patch_size = self.model.config.vision_config.patch_size
        logger.info("LLaVA model loaded on GPU successfully.")

    # ------------------------------------------------------------------ #
    # Image loading helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_s3_uri(uri: str) -> Tuple[str, str]:
        # s3://bucket/key   or   minio://bucket/key
        if "://" not in uri:
            raise ValueError(f"Invalid S3 URI: {uri}")
        scheme, rest = uri.split("://", 1)
        if "/" not in rest:
            raise ValueError(f"Invalid S3 URI (missing key): {uri}")
        bucket, key = rest.split("/", 1)
        return bucket, key

    def _load_from_s3(self, image_id: str) -> Image.Image:
        """Load images from MinIO/S3."""
        if image_id.startswith("s3://") or image_id.startswith("minio://"):
            bucket, key = self._parse_s3_uri(image_id)
        else:
            # default bucket + provided key
            bucket, key = self.s3_bucket, image_id

        logger.info("Fetching images from S3: bucket=%s key=%s", bucket, key)
        obj = self.s3_client.get_object(Bucket=bucket, Key=key)
        body = obj["Body"].read()
        img = Image.open(io.BytesIO(body)).convert("RGB")
        return img

    def _load_from_local(self, image_path: str) -> Image.Image:
        """Load images from local filesystem (debug / dev)."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Local images not found: {image_path}")
        logger.info("Loading local images: %s", image_path)
        return Image.open(image_path).convert("RGB")

    def load_image(self, image_id: str) -> Image.Image:
        """
        New resolution order:
        1) If a file exists under /images/<image_id> → use local
        2) If a full path exists inside the container → use local
        3) Otherwise → try MinIO
        """

        # 1. Check host-mounted /images folder
        local_path = os.path.join("/images", image_id)
        if os.path.exists(local_path):
            logger.info("Loading host images: %s", local_path)
            return Image.open(local_path).convert("RGB")

        # 2. If user passed an absolute/relative file path
        if os.path.exists(image_id):
            logger.info("Loading local filesystem images: %s", image_id)
            return Image.open(image_id).convert("RGB")

        # 3. Otherwise load from MinIO / S3
        logger.info("Using S3/MinIO backend for: %s", image_id)
        return self._load_from_s3(image_id)

    # ------------------------------------------------------------------ #
    # 视觉问答模型
    # ------------------------------------------------------------------ #
    def predict(self, image_id: str, prompt: str) -> str:
        """
        Perform multimodal inference:
        - Resolve images via local/S3
        - Create LLaVA prompt
        - Generate answer
        """
        img = self.load_image(image_id)
        inputs = self.processor(
            images=img,
            text=prompt,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.6,
                do_sample=True,
            )

        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return answer



    # ------------------------------------------------------------------ #
    # 图像→文本（视觉问答模型）
    # ------------------------------------------------------------------ #
    def _verify_vision(self, image_id: str, hypothesis: str) -> str:
        img = self.load_image(image_id)
        prompt = (
            "USER: <image>\n"
            f"Please check whether the hypothesis '{hypothesis}' "
            "is visually supported. Answer yes or no and explain.\nASSISTANT:"
        )
        inputs = self.processor(
            images=img,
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

        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return answer

    # ------------------------------------------------------------------ #
    # 文本→图像验证（视觉问答模型）
    # ------------------------------------------------------------------ #
    def _verify_text_vision(self, image_id: str, text: str) -> str:
        img = self.load_image(image_id)
        prompt = (
            "USER: <image>\n" 
            f"Analyze the following statement:'{text}'"
            "Extract statement entities,Verify whether each entity is covered by the image,Answer yes or no and explain.\nASSISTANT:"
        )
        inputs = self.processor(
            images=img,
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

        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return answer

    # ------------------------------------------------------------------ #
    # 历史文本→新文本验证（文本问答模型）
    # ------------------------------------------------------------------ #
    def _verify_logic(self, context: str, hypothesis: str) -> str:
        prompt = (
        f"""
        USER:
        text1: ({context})
        \n
        text2: ({hypothesis})
        \n
        Compare whether there are contradictions in the expressions of the two texts.Answer 'Contradiction' or 'Consistent'.
        ASSISTANT:
        """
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

        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return answer




# class VisualcoverageEngine:
#     def __init__(self) -> None:
#         self.model_name = "openai/clip-vit-base-patch32"
#         self.model = None
#         self.tokenizer = None
#         self.processor = None
#
#         # MinIO / S3 configuration (cluster-friendly)
#         self.s3_endpoint = os.environ.get("S3_ENDPOINT", "http://minio:9000")
#         self.s3_bucket = os.environ.get("S3_BUCKET", "bvtot-lake")
#         self.s3_access_key = os.environ.get("S3_ACCESS_KEY", "minioadmin")
#         self.s3_secret_key = os.environ.get("S3_SECRET_KEY", "minioadmin")
#
#         self.s3_client = boto3.client(
#             "s3",
#             endpoint_url=self.s3_endpoint,
#             aws_access_key_id=self.s3_access_key,
#             aws_secret_access_key=self.s3_secret_key,
#             config=Config(signature_version="s3v4"),
#             region_name="us-east-1",
#         )
#
#         logger.info(
#             "InferenceEngine S3 configured: endpoint=%s bucket=%s",
#             self.s3_endpoint,
#             self.s3_bucket,
#         )
#
#     # ------------------------------------------------------------------ #
#     # Model loading
#     # 从huggingface上下载模型
#     # ------------------------------------------------------------------ #
#     def download(self) -> None:
#         """Load LLaVA model + tokenizer + processor in 4-bit."""
#         # local_model_path = "D:/BV_TOT/models/llava-1.5-7b-hf"
#         local_model_path = "D:/BV_TOT/models/tinyllava-v1.0-1.1b-hf"
#         # 2. 创建目录
#         os.makedirs(local_model_path, exist_ok=True)
#         logger.info("Loading LLaVA model %s in 4-bit...", self.model_name)
#
#         self.model = LlavaForConditionalGeneration.from_pretrained(
#             self.model_name,
#             cache_dir=local_model_path,  # 下载到指定目录！
#             load_in_4bit=True,
#             torch_dtype=torch.float16,
#             device_map="auto",
#         )
#         self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,cache_dir=local_model_path) #文本编码
#         self.processor = AutoProcessor.from_pretrained(self.model_name,cache_dir=local_model_path) #图像编码
#
#         logger.info("LLaVA model, tokenizer, and processor loaded successfully.")
#     def load(self) -> None:
#         """Load LLaVA model in 4-bit on CPU"""
#         logger.info("Loading LLaVA model %s in 4-bit on CPU...", self.model_name)
#         # 重要：强制使用CPU
#         import torch
#         from transformers import BitsAndBytesConfig
#         # 4-bit量化配置（CPU也需要这个）
#         quantization_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_compute_dtype=torch.float16,  # CPU会用float32，这里保留不影响
#             bnb_4bit_quant_type="nf4",
#             bnb_4bit_use_double_quant=True,
#         )
#         # 从本地加载模型，强制CPU
#         self.model = LlavaForConditionalGeneration.from_pretrained(
#             "D:/BV_TOT_KH/models/tinyllava-v1.0-1.1b-hf/models--YouLiXiya--tinyllava-v1.0-1.1b-hf/snapshots/da5683da67196c90cf7143b7e364236d3c4b0365",
#             # 你的本地模型路径
#             quantization_config=quantization_config,
#             device_map=None,  # 不自动分配
#             torch_dtype=torch.float32,  # CPU用float32
#             local_files_only=True,  # 只读本地
#         )
#         # 强制移到CPU
#         self.model = self.model.to("cpu")
#         self.model.eval()  # 推理模式
#         # 加载tokenizer和processor（也在CPU）
#         self.tokenizer = AutoTokenizer.from_pretrained(
#             "D:/BV_TOT_KH/models/tinyllava-v1.0-1.1b-hf/models--YouLiXiya--tinyllava-v1.0-1.1b-hf/snapshots/da5683da67196c90cf7143b7e364236d3c4b0365",
#             local_files_only=True
#         )
#         self.processor = AutoProcessor.from_pretrained(
#             "D:/BV_TOT_KH/models/tinyllava-v1.0-1.1b-hf/models--YouLiXiya--tinyllava-v1.0-1.1b-hf/snapshots/da5683da67196c90cf7143b7e364236d3c4b0365",
#             local_files_only=True
#         )
#         if self.processor.patch_size is None:
#             # 根据模型类型设置，常见值为 14
#             logger.info("self.processor.patch_size为空")
#             self.processor.patch_size = self.model.config.vision_config.patch_size
#         logger.info("LLaVA model loaded on CPU successfully.")
#
#     # ------------------------------------------------------------------ #
#     # Image loading helpers
#     # ------------------------------------------------------------------ #
#     @staticmethod
#     def _parse_s3_uri(uri: str) -> Tuple[str, str]:
#         # s3://bucket/key   or   minio://bucket/key
#         if "://" not in uri:
#             raise ValueError(f"Invalid S3 URI: {uri}")
#         scheme, rest = uri.split("://", 1)
#         if "/" not in rest:
#             raise ValueError(f"Invalid S3 URI (missing key): {uri}")
#         bucket, key = rest.split("/", 1)
#         return bucket, key
#
#     def _load_from_s3(self, image_id: str) -> Image.Image:
#         """Load images from MinIO/S3."""
#         if image_id.startswith("s3://") or image_id.startswith("minio://"):
#             bucket, key = self._parse_s3_uri(image_id)
#         else:
#             # default bucket + provided key
#             bucket, key = self.s3_bucket, image_id
#
#         logger.info("Fetching images from S3: bucket=%s key=%s", bucket, key)
#         obj = self.s3_client.get_object(Bucket=bucket, Key=key)
#         body = obj["Body"].read()
#         img = Image.open(io.BytesIO(body)).convert("RGB")
#         return img
#
#     def _load_from_local(self, image_path: str) -> Image.Image:
#         """Load images from local filesystem (debug / dev)."""
#         if not os.path.exists(image_path):
#             raise FileNotFoundError(f"Local images not found: {image_path}")
#         logger.info("Loading local images: %s", image_path)
#         return Image.open(image_path).convert("RGB")
#
#     def load_image(self, image_id: str) -> Image.Image:
#         """
#         New resolution order:
#         1) If a file exists under /images/<image_id> → use local
#         2) If a full path exists inside the container → use local
#         3) Otherwise → try MinIO
#         """
#
#         # 1. Check host-mounted /images folder
#         local_path = os.path.join("/images", image_id)
#         if os.path.exists(local_path):
#             logger.info("Loading host images: %s", local_path)
#             return Image.open(local_path).convert("RGB")
#
#         # 2. If user passed an absolute/relative file path
#         if os.path.exists(image_id):
#             logger.info("Loading local filesystem images: %s", image_id)
#             return Image.open(image_id).convert("RGB")
#
#         # 3. Otherwise load from MinIO / S3
#         logger.info("Using S3/MinIO backend for: %s", image_id)
#         return self._load_from_s3(image_id)
#
#     # ------------------------------------------------------------------ #
#     # 文本实体→图像检验
#     # ------------------------------------------------------------------ #
#     def visual_coverage(self, image_id: str, text: str) -> dict:
#         """
#         Vt: Text → Vision 覆盖率验证（CLIP）
#         输入：图片ID + 文本（通常是 Vv 生成的文字）
#         输出：匹配实体、未匹配实体、覆盖率分数
#         """
#         # 1. 加载图片（你已有的方法）
#         img = self.load_image(image_id)
#         # 2. 实体抽取（简单按标点/空格切分）
#         def _extract_entities(text):
#             return [w.strip() for w in re.split(r"[,，.。?？!！\s]", text) if len(w.strip()) > 1]
#
#         entities = _extract_entities(text)
#
#         if not entities:
#             return {
#                 "is_valid": False, #是否有覆盖
#                 "confidence": 0, #覆盖率
#                 "feedback":"No entities to verify", #结果解释
#             }
#
#         # 4. CLIP 逐词验证
#         matched = []
#         missed = []
#         threshold = 25  # CLIP 分数阈值
#         feedback =""
#         for ent in entities:
#             inputs = self.processor(
#                 text=[ent],
#                 images=img,
#                 return_tensors="pt",
#                 padding=True
#             )
#
#             with torch.no_grad():
#                 score = self.model(**inputs).logits_per_image.item()
#
#             if score >= threshold:
#                 matched.append(ent)
#                 feedback=feedback+f"{ent}: 匹配"
#             else:
#                 missed.append(ent)
#                 feedback = feedback + f"{ent}: 不匹配"
#
#         # 5. 计算覆盖率
#         total = len(entities)
#         coverage = len(matched) / total if total > 0 else 1.0
#
#         # 6. 返回
#         return {
#             "is_valid": matched, #是否有覆盖
#             "confidence": coverage, #覆盖率
#             "feedback":feedback, #结果解释
#         }
#
#
#
# #一致性检验
# class LogicalConsistencyEngine:
#     """
#     Cluster-ready multimodal LLaVA engine.
#
#     - Loads model in 4-bit on available GPU(s)
#     - Fetches images from MinIO/S3 (shared object store)
#     - Still supports local paths for debugging
#     """
#
#     def __init__(self) -> None:
#         self.model_name = "facebook/bert-base-mnli"
#         self.model = None
#         self.tokenizer = None
#         self.processor = None
#
#         # MinIO / S3 configuration (cluster-friendly)
#         self.s3_endpoint = os.environ.get("S3_ENDPOINT", "http://minio:9000")
#         self.s3_bucket = os.environ.get("S3_BUCKET", "bvtot-lake")
#         self.s3_access_key = os.environ.get("S3_ACCESS_KEY", "minioadmin")
#         self.s3_secret_key = os.environ.get("S3_SECRET_KEY", "minioadmin")
#
#         self.s3_client = boto3.client(
#             "s3",
#             endpoint_url=self.s3_endpoint,
#             aws_access_key_id=self.s3_access_key,
#             aws_secret_access_key=self.s3_secret_key,
#             config=Config(signature_version="s3v4"),
#             region_name="us-east-1",
#         )
#
#         logger.info(
#             "InferenceEngine S3 configured: endpoint=%s bucket=%s",
#             self.s3_endpoint,
#             self.s3_bucket,
#         )
#
#     # ------------------------------------------------------------------ #
#     # Model loading
#     # 从huggingface上下载模型
#     # ------------------------------------------------------------------ #
#     def download(self) -> None:
#         """Load LLaVA model + tokenizer + processor in 4-bit."""
#         # local_model_path = "D:/BV_TOT/models/llava-1.5-7b-hf"
#         local_model_path = "D:/BV_TOT/models/tinyllava-v1.0-1.1b-hf"
#         # 2. 创建目录
#         os.makedirs(local_model_path, exist_ok=True)
#         logger.info("Loading LLaVA model %s in 4-bit...", self.model_name)
#
#         self.model = LlavaForConditionalGeneration.from_pretrained(
#             self.model_name,
#             cache_dir=local_model_path,  # 下载到指定目录！
#             load_in_4bit=True,
#             torch_dtype=torch.float16,
#             device_map="auto",
#         )
#         self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,cache_dir=local_model_path) #文本编码
#         self.processor = AutoProcessor.from_pretrained(self.model_name,cache_dir=local_model_path) #图像编码
#
#         logger.info("LLaVA model, tokenizer, and processor loaded successfully.")
#     def load(self) -> None:
#         """Load LLaVA model in 4-bit on CPU"""
#         logger.info("Loading LLaVA model %s in 4-bit on CPU...", self.model_name)
#         # 重要：强制使用CPU
#         import torch
#         from transformers import BitsAndBytesConfig
#         # 4-bit量化配置（CPU也需要这个）
#         quantization_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_compute_dtype=torch.float16,  # CPU会用float32，这里保留不影响
#             bnb_4bit_quant_type="nf4",
#             bnb_4bit_use_double_quant=True,
#         )
#         # 从本地加载模型，强制CPU
#         self.model = LlavaForConditionalGeneration.from_pretrained(
#             "D:/BV_TOT_KH/models/tinyllava-v1.0-1.1b-hf/models--YouLiXiya--tinyllava-v1.0-1.1b-hf/snapshots/da5683da67196c90cf7143b7e364236d3c4b0365",
#             # 你的本地模型路径
#             quantization_config=quantization_config,
#             device_map=None,  # 不自动分配
#             torch_dtype=torch.float32,  # CPU用float32
#             local_files_only=True,  # 只读本地
#         )
#         # 强制移到CPU
#         self.model = self.model.to("cpu")
#         self.model.eval()  # 推理模式
#         # 加载tokenizer和processor（也在CPU）
#         self.tokenizer = AutoTokenizer.from_pretrained(
#             "D:/BV_TOT_KH/models/tinyllava-v1.0-1.1b-hf/models--YouLiXiya--tinyllava-v1.0-1.1b-hf/snapshots/da5683da67196c90cf7143b7e364236d3c4b0365",
#             local_files_only=True
#         )
#         self.processor = AutoProcessor.from_pretrained(
#             "D:/BV_TOT_KH/models/tinyllava-v1.0-1.1b-hf/models--YouLiXiya--tinyllava-v1.0-1.1b-hf/snapshots/da5683da67196c90cf7143b7e364236d3c4b0365",
#             local_files_only=True
#         )
#         if self.processor.patch_size is None:
#             # 根据模型类型设置，常见值为 14
#             logger.info("self.processor.patch_size为空")
#             self.processor.patch_size = self.model.config.vision_config.patch_size
#         logger.info("LLaVA model loaded on CPU successfully.")
#     # ------------------------------------------------------------------ #
#     # 历史文本→新生成文本一致性检验
#     # ------------------------------------------------------------------ #
#     def logical_consistency(self, context: str, hypothesis: str) -> dict:
#         """
#         Vt: Text → Vision 覆盖率验证（CLIP）
#         输入：图片ID + 文本（通常是 Vv 生成的文字）
#         输出：匹配实体、未匹配实体、覆盖率分数
#         """
#         inputs = self.tokenizer(
#             context,
#             hypothesis,
#             return_tensors="pt",
#             truncation=True,
#             max_length=256
#         )
#
#         with torch.no_grad():
#             logits = self.model(**inputs).logits
#
#             # 0=矛盾 1=中立 2=蕴含
#             probs = torch.softmax(logits, dim=1)
#             contradiction = probs[0][0].item()
#             entailment = probs[0][2].item()
#
#             is_consistent = contradiction < 0.5
#             confidence = 1.0 - contradiction
#
#         return {
#             "is_consistent": is_consistent,
#             "confidence": confidence,
#             "reason": "Contradiction" if not is_consistent else "Consistent",
#         }
