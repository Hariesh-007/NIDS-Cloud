from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "Cloud NIDS"
    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    database_url: str = "postgresql+psycopg://nids:nids_dev_only@localhost:5432/nids"
    max_upload_mb: int = 100
    firebase_credentials_path: str | None = None
    fcm_min_severity: str = "HIGH"  # CRITICAL or HIGH

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()