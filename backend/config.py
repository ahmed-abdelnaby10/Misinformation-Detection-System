"""
Configuration management for the misinformation detection backend.
Reads from environment variables with sensible defaults.
"""
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Settings
    API_V1_PREFIX: str = "/api/v1"
    PROJECT_NAME: str = "Misinformation Detection System"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # MongoDB Settings
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DB_NAME: str = "misinformation_db"
    
    # ML Model Settings
    MODEL_PATH: str = "./models/multilingual_classifier"
    MODEL_NAME: str = "xlm-roberta-base"  # or "aubmindlab/bert-base-arabertv2"
    MAX_SEQUENCE_LENGTH: int = 512
    BATCH_SIZE: int = 8
    
    # LLM Integration (Optional)
    OPENAI_API_KEY: Optional[str] = None
    LLM_MODEL: str = "gpt-4"
    LLM_TEMPERATURE: float = 0.3
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/app.log"
    
    # Labels
    LABELS: list = ["misinformation", "propaganda", "satire", "neutral"]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()

# Ensure directories exist
Path("logs").mkdir(exist_ok=True)
Path(settings.MODEL_PATH).mkdir(parents=True, exist_ok=True)