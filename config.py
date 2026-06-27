
import os
from pydantic import BaseModel

class Settings(BaseModel):
    # --- Identity ---
    APP_ID: str = os.getenv("APP_ID", "bv-tot-v1")
    API_KEY: str = os.getenv("API_KEY", "dev-secret")

    # --- Caching / Storage ---
    REDIS_URL: str = os.getenv("REDIS_URL", "")  # empty => use in-memory cache

    # --- Backends ---
    GENERATOR_BACKEND: str = os.getenv("GENERATOR_BACKEND", "mock")  # or 'http_vllm'
    VERIFIER_BACKEND: str = os.getenv("VERIFIER_BACKEND", "mock")    # or 'grpc'

    # --- Network Endpoints (for real backends) ---
    GENERATOR_ENDPOINT: str = os.getenv("GENERATOR_ENDPOINT", "http://gpu-cluster-a100:8000/v1/generate")
    VERIFIER_GRPC_TARGET: str = os.getenv("VERIFIER_GRPC_TARGET", "localhost:50051")

    # --- Engine Hyper-params ---
    MAX_DEPTH: int = int(os.getenv("MAX_DEPTH", "4"))
    CANDIDATES_PER_STEP: int = int(os.getenv("CANDIDATES_PER_STEP", "3"))
    BEAM_SIZE: int = int(os.getenv("BEAM_SIZE", "4"))

    # Scoring weights
    ALPHA_V: float = float(os.getenv("ALPHA_V", "0.35"))  # vision→text
    BETA_T: float = float(os.getenv("BETA_T", "0.25"))    # coverage / text→vision
    GAMMA_P: float = float(os.getenv("GAMMA_P", "0.20"))  # language model score
    DELTA_L: float = float(os.getenv("DELTA_L", "0.20"))  # logic

    # Threshold schedule
    TAU0: float = float(os.getenv("TAU0", "0.5"))
    TAU_T: float = float(os.getenv("TAU_T", "0.7"))

    # Timeouts (seconds)
    VERIFY_TIMEOUT_S: float = float(os.getenv("VERIFY_TIMEOUT_S", "1.5"))

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

settings = Settings()
