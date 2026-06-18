from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_model: str = "deepseek/deepseek-chat"
    llm_api_key: str = ""
    llm_base_url: str = ""

    # Vision LLM (fallback)
    vision_model: str = ""
    vision_api_key: str = ""
    vision_base_url: str = ""

    # Detection
    detector_backend: str = "mock"

    # Logging
    log_level: str = "INFO"


settings = Settings()
