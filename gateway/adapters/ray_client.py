"""
Ray Serve HTTP 客户端适配器 / Ray Serve HTTP Client Adapter

这个模块是 gateway 与 Ray Serve 通信的唯一入口，
与 grpc_client.py（gRPC 通道）平行存在、互为备选。
This module is the sole gateway-to-RayServe communication point,
parallel to grpc_client.py (gRPC channel) as an alternative.

切换方式 / How to switch:
  环境变量 USE_RAY_SERVE=true 时，gateway 用本模块调用 Ray Serve HTTP；
  否则默认走 grpc_client.py 走 gRPC。
  When USE_RAY_SERVE=true, gateway uses this module to call Ray Serve HTTP;
  otherwise defaults to grpc_client.py and gRPC.

为什么有两种路径？/ Why two call paths?
  gRPC：二进制、强类型、延迟极低——适合单机 / 小规模部署。
  gRPC: binary, strongly-typed, ultra-low latency — good for single-node / small scale.

  Ray Serve HTTP：自动扩缩容（1→4 GPU Pods）、三个验证器真正并行、
                  Ray Dashboard 可视化——适合 K8s 生产环境。
  Ray Serve HTTP: auto-scaling (1→4 GPU Pods), true 3-verifier parallelism,
                  Ray Dashboard visibility — suited for K8s production.

Ray Serve API 约定 / Ray Serve API contract:
  POST http://ray-serve.bvtot.svc.cluster.local:8001/reason
  Body:  { "image_id": "...", "question": "...",
           "hypothesis": "...", "context": "..." }
  Response: { "answer": "...", "score": 0.0, "verifiers": { "vv": {}, "vt": {}, "vl": {} } }
"""
import logging
import os
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)

# Ray Serve 端点地址 / Ray Serve endpoint address
# 本地开发：http://localhost:8001
# K8s 内部：http://ray-serve.bvtot.svc.cluster.local:8001（由 configmap 注入）
_RAY_SERVE_ENDPOINT = os.getenv(
    "RAY_SERVE_ENDPOINT",
    "http://ray-serve.bvtot.svc.cluster.local:8001",
)

# 单次 HTTP 请求的超时（秒）/ HTTP request timeout in seconds
# ToT 推理最慢约 60s；给足 90s 余量
# ToT inference takes up to ~60s; 90s gives headroom
_REQUEST_TIMEOUT_S = 90.0


class RayServeClient:
    """
    异步 HTTP 客户端，调用 Ray Serve 部署的 BV-ToT 推理管道。
    Async HTTP client that calls the Ray Serve BV-ToT inference pipeline.

    接口与 GPUClusterClient（grpc_client.py）保持一致：
    Interface matches GPUClusterClient (grpc_client.py):
      - inference(image_id, prompt) → Optional[object]
      - verify_visual(image_id, hypothesis) → Optional[object]
      - verify_textvisioncoverage(image_id, text) → Optional[object]
      - verify_logical_consistency(history, hypothesis) → Optional[object]
    这样 gateway 切换后端时不需要改任何上层代码。
    This lets gateway switch backends without changing any upstream code.

    注意：Ray Serve 管道内部已经并行执行3个验证器；
    这里提供单独验证器方法是为了保持接口兼容，内部仍走同一个管道。
    Note: Ray Serve pipeline already runs 3 verifiers in parallel internally;
    the individual verifier methods here exist for interface compatibility only.
    """

    def __init__(self) -> None:
        self._endpoint = _RAY_SERVE_ENDPOINT.rstrip("/")
        logger.info(
            "RayServeClient 初始化 / RayServeClient initialized, endpoint=%s",
            self._endpoint,
        )

    async def _post(self, path: str, payload: dict) -> Optional[dict]:
        """
        发送 HTTP POST 请求，统一做超时处理和错误降级。
        Send HTTP POST; centralized timeout and error degradation.

        失败时返回 None（不抛异常），与 GPUClusterClient 行为一致。
        Returns None on failure (no exception), matching GPUClusterClient behavior.
        """
        url = f"{self._endpoint}{path}"
        timeout = aiohttp.ClientTimeout(total=_REQUEST_TIMEOUT_S)

        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        logger.error(
                            "Ray Serve 返回非 200 / Ray Serve returned non-200: "
                            "status=%d url=%s body=%.200s",
                            resp.status, url, text,
                        )
                        return None
                    return await resp.json()

        except aiohttp.ClientConnectorError:
            logger.error(
                "无法连接到 Ray Serve / Cannot connect to Ray Serve: %s "
                "（检查 ray-serve Service 是否运行 / check ray-serve Service is running）",
                url,
            )
            return None
        except asyncio.TimeoutError:
            logger.error("Ray Serve 请求超时 / Ray Serve request timed out: %s", url)
            return None
        except Exception as exc:
            logger.error("Ray Serve 调用异常 / Ray Serve call failed: %s", exc, exc_info=True)
            return None

    async def inference(self, image_id: str, prompt: str) -> Optional[Any]:
        """Call vllm OpenAI-compatible API directly when RAY_SERVE_ENDPOINT points to vllm."""
        vllm_url = _RAY_SERVE_ENDPOINT.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": os.getenv("VLLM_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "temperature": 0.7,
        }
        try:
            timeout = aiohttp.ClientTimeout(total=_REQUEST_TIMEOUT_S)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(vllm_url, json=payload) as resp:
                    if resp.status != 200:
                        logger.error("vllm returned %s", resp.status)
                        return None
                    data = await resp.json()
                    text = data["choices"][0]["message"]["content"]
                    return _DictResponse(text=text, raw=data)
        except Exception as exc:
            logger.error("vllm call failed: %s", exc)
            return None

    async def verify_visual(self, image_id: str, hypothesis: str) -> Optional[Any]:
        """
        调用 Ray Serve 管道运行 Vv 视觉验证。
        Call Ray Serve pipeline for Vv visual verification.
        管道内部并行所有验证，这里取 vv 部分。
        Pipeline runs all verifiers in parallel; we extract the vv result.
        """
        data = await self._post("/reason", {
            "image_id": image_id,
            "hypothesis": hypothesis,
        })
        if data is None:
            return None
        vv = data.get("verifiers", {}).get("vv", {})
        return _DictResponse(
            is_valid=vv.get("is_valid", False),
            confidence=vv.get("confidence", 0.0),
            feedback=vv.get("feedback", ""),
            raw=vv,
        )

    async def verify_textvisioncoverage(self, image_id: str, text: str) -> Optional[Any]:
        """
        调用 Ray Serve 管道运行 Vt 文本视觉覆盖验证。
        Call Ray Serve pipeline for Vt text-vision coverage verification.
        """
        data = await self._post("/reason", {
            "image_id": image_id,
            "hypothesis": text,
        })
        if data is None:
            return None
        vt = data.get("verifiers", {}).get("vt", {})
        return _DictResponse(
            is_valid=vt.get("is_valid", False),
            confidence=vt.get("confidence", 0.0),
            feedback=vt.get("feedback", ""),
            raw=vt,
        )

    async def verify_logical_consistency(self, history: str, hypothesis: str) -> Optional[Any]:
        """
        调用 Ray Serve 管道运行 Vl 逻辑一致性验证。
        Call Ray Serve pipeline for Vl logical consistency verification.
        """
        data = await self._post("/reason", {
            "context": history,
            "hypothesis": hypothesis,
        })
        if data is None:
            return None
        vl = data.get("verifiers", {}).get("vl", {})
        return _DictResponse(
            is_consistent=vl.get("is_consistent", False),
            confidence=vl.get("confidence", 0.0),
            reason=vl.get("reason", ""),
            raw=vl,
        )


class _DictResponse:
    """
    把 dict 包装成对象，让 gateway 上层代码通过 .属性 访问，无需改动调用方。
    Wraps a dict as an object so gateway code accesses results via .attribute,
    requiring zero changes to callers.

    例 / Example:
      resp = _DictResponse(text="hello", raw={...})
      resp.text  # → "hello"
    """
    def __init__(self, **kwargs: Any):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __repr__(self) -> str:
        return f"_DictResponse({self.__dict__})"


# ── 工厂函数：根据环境变量选择 gRPC 还是 Ray Serve 客户端 ─────────────────────
# Factory function: pick gRPC or Ray Serve client based on env var
def get_worker_client():
    """
    返回当前配置下的 worker 客户端实例。
    Return the worker client instance for the current configuration.

    使用方式（gateway/core/brain.py 里调用）/ Usage (called in gateway/core/brain.py):
      from gateway.adapters.ray_client import get_worker_client
      client = get_worker_client()   # 自动选择后端 / auto-selects backend
      result = await client.inference(image_id, prompt)
    """
    use_ray = os.getenv("USE_RAY_SERVE", "false").lower() == "true"
    if use_ray:
        logger.info("使用 Ray Serve 客户端 / Using RayServeClient")
        return RayServeClient()
    else:
        # 默认走 gRPC（本地开发、单机部署）
        # Default to gRPC (local dev, single-node deployment)
        from gateway.adapters.grpc_client import GPUClusterClient
        logger.info("使用 gRPC 客户端 / Using GPUClusterClient (gRPC)")
        return GPUClusterClient()
