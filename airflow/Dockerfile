# ════════════════════════════════════════════════════════════════════════════════
# BV-ToT Airflow 自定义镜像 / Custom Airflow Image
#
# 基于官方 apache/airflow 镜像，额外安装 BV-ToT 项目所需的 Python 依赖。
# Based on official apache/airflow image, adds BV-ToT project Python dependencies.
#
# 为什么需要自定义镜像 / Why a custom image:
#   官方镜像没有 mlflow、boto3 等包，DAG 里需要这些包才能运行。
#   The official image lacks mlflow, boto3 etc. needed by our DAGs.
# ════════════════════════════════════════════════════════════════════════════════
FROM apache/airflow:2.9.0-python3.11

# 切换到 airflow 用户安装包（官方镜像规范）
# Install packages as the airflow user (official image convention)
USER airflow

# 安装 BV-ToT DAG 运行所需的 Python 包
# Install Python packages required by BV-ToT DAGs
RUN pip install --no-cache-dir \
    mlflow==2.11.3          \
    boto3==1.34.0           \
    requests==2.31.0        \
    pydantic==2.6.0         \
    pydantic-settings==2.1.0 \
    pandas==2.2.0           \
    # pyspark 较重，仅在需要完整 Spark 支持时安装
    # pyspark is heavy — install only when full Spark support is needed
    # pyspark==3.5.0 \
    redis==5.0.1

# 把项目代码挂载点写入 PYTHONPATH，让 DAG 能 import common.*
# Add project mount point to PYTHONPATH so DAGs can import common.*
ENV PYTHONPATH="/opt/airflow/project:${PYTHONPATH}"
