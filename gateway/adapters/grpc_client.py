import logging
from typing import Optional

import grpc

from common.config import settings

logger = logging.getLogger(__name__)

#构建请求通过grpc与服务端通信
class GPUClusterClient:
    """Async gRPC client to talk to the GPU worker service."""
    " gRPC 异步客户端，用于与 GPU 工作服务进行通信"

    #从配置中获取 GPU worker 的目标地址
    #例如："localhost:50051" 或 "gpu-worker-service:50051"
    def __init__(self) -> None:
        self._target = settings.GPU_WORKER_TARGET

    #图片问答推理
    async def inference(self, image_id: str, prompt: str) -> Optional[object]:
        """Call the VerifyVisual RPC on the worker.

        Returns the raw protobuf response on success, or None on any
        gRPC error or if the protobuf stubs are missing.
        """
        """在工作节点上调用 VerifyVisual RPC。
        成功时返回原始 protobuf 响应，如果出现任何 gRPC 错误或缺少 protobuf stub，则返回 None。"""
        try:
            from common.protos import verifier_pb2, verifier_pb2_grpc  # type: ignore
        except ImportError:
            logger.error(
                "Failed to import verifier_pb2 / verifier_pb2_grpc. "
                "Run protoc for common/protos/verifier.proto first.",
            )
            return None

        async with grpc.aio.insecure_channel(self._target) as channel:
            stub = verifier_pb2_grpc.VerifierServiceStub(channel) #初始化客户端服务端服务
            #构建请求
            request = verifier_pb2.InferenceRequest(
                image_id=image_id,
                prompt=prompt,
            )
            try:
                return await stub.RunInference(request, timeout=500.0)#以客户端发送请求返回视觉验证文本的结果
            except grpc.aio.AioRpcError as exc:
                logger.error("VerifyVisual RPC failed: %s", exc, exc_info=True)
                return None





    #验证视觉假设→文本
    async def verify_visual(self, image_id: str, hypothesis: str) -> Optional[object]:
        """Call the VerifyVisual RPC on the worker.

        Returns the raw protobuf response on success, or None on any
        gRPC error or if the protobuf stubs are missing.
        """
        """在工作节点上调用 VerifyVisual RPC。
        成功时返回原始 protobuf 响应，如果出现任何 gRPC 错误或缺少 protobuf stub，则返回 None。"""
        try:
            from common.protos import verifier_pb2, verifier_pb2_grpc  # type: ignore
        except ImportError:
            logger.error(
                "Failed to import verifier_pb2 / verifier_pb2_grpc. "
                "Run protoc for common/protos/verifier.proto first.",
            )
            return None

        async with grpc.aio.insecure_channel(self._target) as channel:
            stub = verifier_pb2_grpc.VerifierServiceStub(channel) #初始化客户端服务端服务
            #构建请求
            request = verifier_pb2.VisualRequest(
                image_id=image_id,
                hypothesis=hypothesis,
            )
            try:
                return await stub.VerifyVisual(request, timeout=500.0)#以客户端发送请求返回视觉验证文本的结果
            except grpc.aio.AioRpcError as exc:
                logger.error("VerifyVisual RPC failed: %s", exc, exc_info=True)
                return None


    #验证文本→图像
    async def verify_textvisioncoverage(self, image_id: str, text: str) -> Optional[object]:
        """Call the VerifyVisual RPC on the worker.

        Returns the raw protobuf response on success, or None on any
        gRPC error or if the protobuf stubs are missing.
        """
        """在工作节点上调用 VerifyVisual RPC。
        成功时返回原始 protobuf 响应，如果出现任何 gRPC 错误或缺少 protobuf stub，则返回 None。"""
        try:
            from common.protos import verifier_pb2, verifier_pb2_grpc  # type: ignore
        except ImportError:
            logger.error(
                "Failed to import verifier_pb2 / verifier_pb2_grpc. "
                "Run protoc for common/protos/verifier.proto first.",
            )
            return None

        async with grpc.aio.insecure_channel(self._target) as channel:
            stub = verifier_pb2_grpc.VerifierServiceStub(channel) #初始化客户端服务端服务
            #构建请求
            request = verifier_pb2.TextVisionRequest(
                image_id=image_id,
                text=text,
            )
            try:
                return await stub.VerifyTextVisionCoverage(request, timeout=500.0)#以客户端发送请求返回视觉验证文本的结果
            except grpc.aio.AioRpcError as exc:
                logger.error("VerifyVisual RPC failed: %s", exc, exc_info=True)
                return None


    #验证一致性
    async def verify_logical_consistency(self, history: str, hypothesis: str) -> Optional[object]:
        """Call the VerifyVisual RPC on the worker.

        Returns the raw protobuf response on success, or None on any
        gRPC error or if the protobuf stubs are missing.
        """
        """在工作节点上调用 VerifyVisual RPC。
        成功时返回原始 protobuf 响应，如果出现任何 gRPC 错误或缺少 protobuf stub，则返回 None。"""
        try:
            from common.protos import verifier_pb2, verifier_pb2_grpc  # type: ignore
        except ImportError:
            logger.error(
                "Failed to import verifier_pb2 / verifier_pb2_grpc. "
                "Run protoc for common/protos/verifier.proto first.",
            )
            return None

        async with grpc.aio.insecure_channel(self._target) as channel:
            stub = verifier_pb2_grpc.VerifierServiceStub(channel) #初始化客户端服务端服务
            #构建请求
            request = verifier_pb2.LogicalConsistencyRequest(
                context=history,
                hypothesis=hypothesis,
            )
            try:
                return await stub.VerifyLogicalConsistency(request, timeout=500.0)#以客户端发送请求返回视觉验证文本的结果
            except grpc.aio.AioRpcError as exc:
                logger.error("VerifyVisual RPC failed: %s", exc, exc_info=True)
                return None