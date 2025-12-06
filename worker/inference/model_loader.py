import io
import os
import logging
from typing import Tuple

import boto3
from botocore.config import Config
from PIL import Image

import torch
from transformers import (
    LlavaForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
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
        self.model_name = "llava-hf/llava-1.5-7b-hf"
        self.model = None
        self.tokenizer = None
        self.processor = None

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
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Load LLaVA model + tokenizer + processor in 4-bit."""
        logger.info("Loading LLaVA model %s in 4-bit...", self.model_name)

        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_name,
            load_in_4bit=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.processor = AutoProcessor.from_pretrained(self.model_name)

        logger.info("LLaVA model, tokenizer, and processor loaded successfully.")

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
        """Load image from MinIO/S3."""
        if image_id.startswith("s3://") or image_id.startswith("minio://"):
            bucket, key = self._parse_s3_uri(image_id)
        else:
            # default bucket + provided key
            bucket, key = self.s3_bucket, image_id

        logger.info("Fetching image from S3: bucket=%s key=%s", bucket, key)
        obj = self.s3_client.get_object(Bucket=bucket, Key=key)
        body = obj["Body"].read()
        img = Image.open(io.BytesIO(body)).convert("RGB")
        return img

    def _load_from_local(self, image_path: str) -> Image.Image:
        """Load image from local filesystem (debug / dev)."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Local image not found: {image_path}")
        logger.info("Loading local image: %s", image_path)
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
            logger.info("Loading host image: %s", local_path)
            return Image.open(local_path).convert("RGB")

        # 2. If user passed an absolute/relative file path
        if os.path.exists(image_id):
            logger.info("Loading local filesystem image: %s", image_id)
            return Image.open(image_id).convert("RGB")

        # 3. Otherwise load from MinIO / S3
        logger.info("Using S3/MinIO backend for: %s", image_id)
        return self._load_from_s3(image_id)



    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def predict(self, image_id: str, hypothesis: str) -> str:
        """
        Perform multimodal inference:
        - Resolve image via local/S3
        - Create LLaVA prompt
        - Generate answer
        """
        img = self.load_image(image_id)

        prompt = (
            "USER: <image>\n\n"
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
            )

        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return answer
