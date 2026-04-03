import logging
from concurrent import futures
import grpc
import torch
import sys
from common.config import settings
from worker.inference.model_loader import InferenceEngine

from common.protos import verifier_pb2, verifier_pb2_grpc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.append('D:/my_project/modules')
class WorkerService(verifier_pb2_grpc.VerifierServiceServicer):
    """Full BV-ToT GPU Worker implementation."""

    def __init__(self):
        self.inferenceengine = InferenceEngine() #实例初始化
        # self.inferenceengine.download()
        # self.inferenceengine.localload()  # 本地模型加载
        self.inferenceengine.onlineload() #线上模型加载

        # self.visualcoverageengine = VisualcoverageEngine() #实例初始化
        # self.visualcoverageengine.load() #模型加载
        # self.logicalconsistencyengine = LogicalConsistencyEngine() #实例初始化
        # self.logicalconsistencyengine.load() #模型加载

    # ----------------------------------------------------
    # 1. Health check
    # ----------------------------------------------------
    def Ping(self, request, context):
        return verifier_pb2.PingResponse(msg=f"pong: {request.msg}")

    # ----------------------------------------------------
    # 2. GPU Information
    # 获取当前服务器的GPU状态：
    # GPU名称（如"RTX 4090"）
    # CUDA版本
    # 显存总量（MB）
    # 显存剩余（MB）
    # 温度和使用率（当前返回0.0，预留了NVML集成接口）
    # 如果无GPU，返回"CPU_ONLY"状态。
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
    #接收文本提示(prompt),看图生成推理结果
    #调用AI模型生成回复
    #返回生成的文本
    # ----------------------------------------------------
    def RunInference(self, request, context):
        logger.info("GPU VerifyVisual request: %s", request.image_id)
        try:
                generated = self.inferenceengine.predict(
                image_id=request.image_id,
                prompt=request.prompt
                )
        except Exception as exc:
                logger.error("Inference failed: %s", exc, exc_info=True)
                context.set_details(str(exc))
                context.set_code(grpc.StatusCode.INTERNAL)
                return verifier_pb2.InferenceResponse(
                text="ERROR"
                )
        return verifier_pb2.InferenceResponse(
                text=generated,
        )

    # ----------------------------------------------------
    # ----------------------------------------------------
    def VerifyVisual(self, request, context):
        logger.info(
            "GPU VerifyVisual request: image_id=%s hypothesis=%s",
            request.image_id,
            request.hypothesis,
        )

        try:
            generated = self.inferenceengine._verify_vision(
                image_id=request.image_id,
                hypothesis=request.hypothesis,
            )
        except Exception as exc:
            logger.error("Visual inference failed: %s", exc, exc_info=True)
            context.set_details(str(exc))
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.VisualResponse(
                is_valid=False,
                confidence=0.0,
                feedback="Error during visual inference.",
            )

        text = generated.lower()
        is_valid = (("yes" in text) or ("Yes" in text) or ("no" not in text))
        confidence = 0.9 if is_valid else 0.2

        return verifier_pb2.VisualResponse(
            is_valid=is_valid,
            confidence=confidence,
            feedback=generated,
        )

#答案里的实体是否可以在图片里找到
    def VerifyTextVisionCoverage(self, request, context):
        logger.info("GPU VerifyVisual request: %s", request.image_id)
        try:
                generated = self.inferenceengine._verify_text_vision(
                image_id=request.image_id,
                text=request.text
                )
        except Exception as exc:
                logger.error("Visual inference failed: %s", exc, exc_info=True)
                context.set_details(str(exc))
                context.set_code(grpc.StatusCode.INTERNAL)
                return verifier_pb2.TextVisionResponse(
                is_valid=False,
                confidence=0.0,
                feedback="Error during visual inference."
                )
        #计算覆盖率
        # coverage_line = [line for line in generated.split("\n") if "Coverage:" in line][0]
        # coverage = float(coverage_line.split(":")[1].strip())
        # is_consistent = (coverage > 0.5)
        # confidence = 0.9 if is_consistent else 0.2
        text = generated.lower()
        is_consistent = (("yes" in text) or ("Yes" in text) or ("no" not in text))
        confidence = 0.9 if is_consistent else 0.2

        return verifier_pb2.TextVisionResponse(
                is_valid=is_consistent,
                confidence=confidence,
                feedback=generated,
        )


#前后回答的一致性
    def VerifyLogicalConsistency(self, request, context):
        logger.info(f"Vl Logic Check: context='{request.context}' → hypothesis='{request.hypothesis}'")
        engine = InferenceEngine()
        try:
            generated = self.inferenceengine._verify_logic(
                context=request.context,
                hypothesis=request.hypothesis
            )
        except Exception as exc:
            logger.error(f"Vt error: {exc}")
            return verifier_pb2.LogicalConsistencyResponse(
                is_consistent=0.0,
                confidence=0.0,
                reason="No entities to verify",
            )

        #计算一致性得分
        text = generated.lower()
        is_consistent = (("Consistent" in text) or ("Contradiction" not in text))
        confidence = 0.9 if is_consistent else 0.2

        return verifier_pb2.LogicalConsistencyResponse(
                is_consistent=is_consistent,
                confidence=confidence,
                reason=generated,
        )

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16)) #创建线程池
    port = settings.GPU_WORKER_TARGET.split(":")[-1] or "50051" #获取端口号

    verifier_pb2_grpc.add_VerifierServiceServicer_to_server(WorkerService(), server)#创建你的服务实现实例（包含VerifyVisual等方法）
    server.add_insecure_port(f"[::]:{port}")#监听端口

    logger.info("GPU Worker listening on port %s", port)
    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
