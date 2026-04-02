"""Shared library for BV-ToT services.

This package is deployed into all service containers via PYTHONPATH=/app
so gateway, worker, and data_ops can reuse configuration, schemas,
and gRPC contracts.
"""
