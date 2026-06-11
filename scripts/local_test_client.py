"""
修正版的本地测试客户端 - 适配你的 proto 定义
"""

import grpc
import base64
import time
from PIL import Image
import io
import os
import sys

# 导入生成的proto代码
import common.protos.verifier_pb2 as verifier_pb2
import common.protos.verifier_pb2_grpc as verifier_pb2_grpc


class LocalTester:
    def __init__(self, server_address="localhost:50051"):
        self.server_address = server_address
        self.channel = None
        self.stub = None

    def connect(self):
        """连接到本地服务"""
        try:
            self.channel = grpc.insecure_channel(self.server_address)
            self.stub = verifier_pb2_grpc.VerifierServiceStub(self.channel)

            # 测试连接
            grpc.channel_ready_future(self.channel).result(timeout=5)
            print(f"✅ 成功连接到服务 {self.server_address}")
            return True
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False

    def test_ping(self):
        """测试 Ping 方法（健康检查）"""
        print("\n" + "=" * 50)
        print("1. 测试 Ping 方法")
        print("=" * 50)

        try:
            # 创建 Ping 请求
            request = verifier_pb2.PingRequest(msg="Hello from client!")

            # 调用 Ping
            start_time = time.time()
            response = self.stub.Ping(request, timeout=5)
            elapsed = (time.time() - start_time) * 1000

            print(f"✅ Ping 成功 (耗时: {elapsed:.1f}ms)")
            print(f"   发送: {request.msg}")
            print(f"   响应: {response.msg}")

            return True

        except grpc.RpcError as e:
            print(f"❌ Ping 失败: {e.code()} - {e.details()}")
            return False

    def test_get_gpu_info(self):
        """测试获取 GPU 信息"""
        print("\n" + "=" * 50)
        print("2. 测试 GetGPUInfo 方法")
        print("=" * 50)

        try:
            request = verifier_pb2.GPUInfoRequest()
            response = self.stub.GetGPUInfo(request, timeout=5)

            print(f"✅ GPU 信息:")
            print(f"   GPU 名称: {response.gpu_name}")
            print(f"   CUDA 版本: {response.cuda_version}")
            print(f"   显存总量: {response.vram_total} MB")
            print(f"   显存空闲: {response.vram_free} MB")
            print(f"   温度: {response.temperature}°C")
            print(f"   利用率: {response.utilization}%")

            return response

        except Exception as e:
            print(f"❌ 获取 GPU 信息失败: {e}")
            return None

    def test_inference(self, prompt):
        """测试文本推理"""
        print("\n" + "=" * 50)
        print("3. 测试 RunInference 方法")
        print("=" * 50)
        print(f"提示: {prompt}")

        try:
            request = verifier_pb2.InferenceRequest(prompt=prompt)

            start_time = time.time()
            response = self.stub.RunInference(request, timeout=30)
            elapsed = (time.time() - start_time) * 1000

            print(f"✅ 推理完成 (耗时: {elapsed:.1f}ms)")
            print(f"   响应: {response.text}")

            return response

        except Exception as e:
            print(f"❌ 推理失败: {e}")
            return None

    def test_verify_visual(self, image_id, hypothesis):
        """测试视觉验证"""
        print("\n" + "=" * 50)
        print("4. 测试 VerifyVisual 方法")
        print("=" * 50)
        print(f"图片ID: {image_id}")
        print(f"假设: {hypothesis}")

        try:
            request = verifier_pb2.VisualRequest(
                image_id=image_id,
                hypothesis=hypothesis
            )

            start_time = time.time()
            response = self.stub.VerifyVisual(request, timeout=300)
            elapsed = (time.time() - start_time) * 1000

            print(f"✅ 验证完成 (耗时: {elapsed:.1f}ms)")
            print(f"   是否有效: {response.is_valid}")
            print(f"   置信度: {response.confidence:.2f}")
            print(f"   反馈: {response.feedback}")

            return response

        except Exception as e:
            print(f"❌ 验证失败: {e}")
            return None


def main():
    """主测试函数"""
    print("🚀 LLaVA gRPC 服务本地测试 (适配版)")
    print("=" * 50)

    # 创建测试器
    tester = LocalTester("localhost:50051")

    # 连接服务
    if not tester.connect():
        print("\n💡 提示: 请先在另一个终端运行服务端")
        return

    # 运行测试
    input("\n按 Enter 开始测试...")

    # 1. 测试 Ping
    tester.test_ping()

    # 2. 测试 GPU 信息
    tester.test_get_gpu_info()

    # 3. 测试推理
    # tester.test_inference("What is the capital of France?")

    # 4. 如果有图片，测试视觉验证
    test_image_id = "D:\\BV_TOT_KH\\images\\cat.jpg"  # 假设的图片ID
    test_hypothesis = "This images contains a cat"
    tester.test_verify_visual(test_image_id, test_hypothesis)

    print("\n" + "=" * 50)
    print("✅ 所有测试完成")
    print("=" * 50)


if __name__ == "__main__":
    main()