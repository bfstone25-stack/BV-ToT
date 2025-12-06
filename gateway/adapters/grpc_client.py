import logging
from typing import Optional

import grpc

from common.config import settings

logger = logging.getLogger(__name__)


class GPUClusterClient:
    """Async gRPC client to talk to the GPU worker service."""

    def __init__(self) -> None:
        self._target = settings.GPU_WORKER_TARGET

    async def verify_visual(self, image_id: str, hypothesis: str) -> Optional[object]:
        """Call the VerifyVisual RPC on the worker.

        Returns the raw protobuf response on success, or None on any
        gRPC error or if the protobuf stubs are missing.
        """
        try:
            from common.protos import verifier_pb2, verifier_pb2_grpc  # type: ignore
        except ImportError:
            logger.error(
                "Failed to import verifier_pb2 / verifier_pb2_grpc. "
                "Run protoc for common/protos/verifier.proto first.",
            )
            return None

        async with grpc.aio.insecure_channel(self._target) as channel:
            stub = verifier_pb2_grpc.VerifierServiceStub(channel)
            request = verifier_pb2.VisualRequest(
                image_id=image_id,
                hypothesis=hypothesis,
            )
            try:
                return await stub.VerifyVisual(request, timeout=60.0)
            except grpc.aio.AioRpcError as exc:
                logger.error("VerifyVisual RPC failed: %s", exc, exc_info=True)
                return None
