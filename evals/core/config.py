"""
evals.core.config — application settings loaded from environment / .env file.

Uses pydantic-settings so every value is typed and validated at startup.
Pattern: import `settings` wherever you need a config value — don't read os.environ directly.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM provider keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Model used for LLM-as-judge scoring
    judge_model: str = "gpt-4o-mini"

    # Model used to compute semantic similarity embeddings
    embedding_model: str = "text-embedding-3-small"

    # App environment — useful for conditional behaviour in tests vs. prod
    app_env: str = "development"

    class Config:
        env_file = ".env"


# Singleton — import this everywhere rather than instantiating Settings() again
settings = Settings()
