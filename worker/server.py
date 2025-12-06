import logging
from concurrent import futures
import grpc
import torch

from common.config import settings
from worker.inference.model_loader import InferenceEngine

from common.protos import verifier_pb2, verifier_pb2_grpc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WorkerService(verifier_pb2_grpc.VerifierServiceServicer):
    """Full BV-ToT GPU Worker implementation."""

    def __init__(self):
        self.engine = InferenceEngine()
        self.engine.load()

    # ----------------------------------------------------
    # 1. Health check
    # ----------------------------------------------------
    def Ping(self, request, context):
        return verifier_pb2.PingResponse(msg=f"pong: {request.msg}")

    # ----------------------------------------------------
    # 2. GPU Information
    # ----------------------------------------------------
    def GetGPUInfo(self, request, context):
        try:
            if not torch.cuda.is_available():
                return verifier_pb2.GPUInfoResponse(
                    gpu_name="CPU_ONLY",
                    cuda_version="NONE",
                    vram_total=0,
                    vram_free=0,
                    temperature=0.0,
                    utilization=0.0,
                )

            gpu_id = 0
            props = torch.cuda.get_device_properties(gpu_id)
            total = props.total_memory // (1024**2)
            free = torch.cuda.mem_get_info(gpu_id)[0] // (1024**2)

            return verifier_pb2.GPUInfoResponse(
                gpu_name=props.name,
                cuda_version=torch.version.cuda,
                vram_total=total,
                vram_free=free,
                temperature=0.0,   # optional: integrate NVML
                utilization=0.0,   # optional: integrate NVML
            )
        except Exception as exc:
            logger.error("GPU info error: %s", exc)
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.GPUInfoResponse()

    # ----------------------------------------------------
    # 3. General text inference (RunInference)
    # ----------------------------------------------------
    def RunInference(self, request, context):
        prompt = request.prompt
        logger.info("Running inference: %s", prompt)

        try:
            out = self.engine.predict(prompt)
            return verifier_pb2.InferenceResponse(text=out)
        except Exception as exc:
            logger.error("Inference failed: %s", exc)
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.InferenceResponse(text="ERROR")

    # ----------------------------------------------------
    # 4. Your original visual verification
    # ----------------------------------------------------
    def VerifyVisual(self, request, context):
        logger.info(
            "GPU VerifyVisual request: image_id=%s hypothesis=%s",
            request.image_id,
            request.hypothesis,
        )

        try:
            generated = self.engine.predict(
                image_id=request.image_id,
                hypothesis=request.hypothesis,
            )
        except Exception as exc:
            logger.error("Visual inference failed: %s", exc, exc_info=True)
            context.set_details(str(exc))
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.VerificationResponse(
                is_valid=False,
                confidence=0.0,
                feedback="Error during visual inference.",
            )

        text = generated.lower()
        is_valid = ("yes" in text and "no" not in text)
        confidence = 0.9 if is_valid else 0.2

        return verifier_pb2.VerificationResponse(
            is_valid=is_valid,
            confidence=confidence,
            feedback=generated,
        )


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    port = settings.GPU_WORKER_TARGET.split(":")[-1] or "50051"

    verifier_pb2_grpc.add_VerifierServiceServicer_to_server(WorkerService(), server)
    server.add_insecure_port(f"[::]:{port}")

    logger.info("GPU Worker listening on port %s", port)
    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
