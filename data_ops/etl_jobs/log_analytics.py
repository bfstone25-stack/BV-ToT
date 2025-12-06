import time
import logging

from pyspark.sql import SparkSession

from common.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_etl_loop() -> None:
    """Example Spark ETL loop for log analytics.

    In a production system this job would:
    - Periodically read raw reasoning traces from an object store.
    - Normalize and aggregate metrics (latency, depth, scores).
    - Write summary tables for dashboards or downstream modeling.
    """
    logger.info("Starting Spark session for BV-ToT ETL...")
    spark = (
        SparkSession.builder.appName("BV-ToT-ETL")
        .master(settings.SPARK_MASTER)
        .config("spark.hadoop.fs.s3a.endpoint", settings.S3_ENDPOINT)
        .config("spark.hadoop.fs.s3a.access.key", settings.S3_ACCESS_KEY)
        .config("spark.hadoop.fs.s3a.secret.key", settings.S3_SECRET_KEY)
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .getOrCreate()
    )

    logger.info("Spark session started. Entering polling loop.")
    while True:
        try:
            logger.info("Running ETL batch over reasoning logs...")
            # df = spark.read.json(f"s3a://{settings.S3_BUCKET}/logs/*.json")
            # ... transform df and write aggregates ...
        except Exception as exc:
            logger.warning("ETL batch failed: %s", exc)
        finally:
            time.sleep(60)


if __name__ == "__main__":
    run_etl_loop()
