FROM jupyter/pyspark-notebook:latest

USER root

# Install Hadoop S3A connector + AWS SDK (both required)
RUN wget https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.6/hadoop-aws-3.3.6.jar -P /usr/local/spark/jars/ && \
    wget https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.767/aws-java-sdk-bundle-1.12.767.jar -P /usr/local/spark/jars/

RUN chmod 644 /usr/local/spark/jars/*.jar

USER $NB_UID

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir \
    boto3 \
    pydantic \
    pydantic-settings \
    pyspark==3.5.1 \
    numpy \
    pandas

COPY common/ /app/common/
COPY data_ops/ /app/data_ops/

ENV PYTHONPATH=/app

CMD ["python", "data_ops/etl_jobs/log_analytics.py"]

# 🚀 Fix the “unhealthy” container state caused by Jupyter healthcheck
HEALTHCHECK NONE