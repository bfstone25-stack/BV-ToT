"""Gateway service ("The Brain").

Responsibilities:
- Expose the public HTTP API.
- Orchestrate BV-ToT reasoning with LangGraph.
- Call the GPU worker via gRPC.
- Optionally use Redis and S3 for caching and object storage.
"""
