"""Gateway service ("The Brain").

Responsibilities:
- Expose the public HTTP API.
- Orchestrate BV-ToT reasoning with LangGraph.
- Call the GPU worker via gRPC.
- Optionally use Redis and S3 for caching and object storage.
"""
"""对外提供 HTTP API 接口

使用 LangGraph 编排 BV-ToT 推理流程

通过 gRPC 调用 GPU 工作节点

可选使用 Redis 和 S3 进行缓存和对象存储"""