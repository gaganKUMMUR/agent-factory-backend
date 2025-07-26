from pydantic_settings import BaseSettings
import os
from pathlib import Path

class Settings(BaseSettings):
    GOOGLE_API_KEY: str
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    GENERATED_AGENTS_DIR: Path = BASE_DIR / "generated_agents"
    DATABASE_URL: str = f"sqlite+aiosqlite:///{BASE_DIR / 'agents.db'}"

    class Config:
        env_file = ".env"

settings = Settings()

# Ensure the directory for generated agents exists
settings.GENERATED_AGENTS_DIR.mkdir(parents=True, exist_ok=True)