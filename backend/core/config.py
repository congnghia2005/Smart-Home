"""Quản lý cấu hình Backend đọc từ file .env bằng pydantic-settings (không in/log secret)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Cấu hình trung tâm của hệ thống Nhà Thông Minh."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # 1. App & JWT Security
    APP_ENV: str = "development"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000

    JWT_SECRET_KEY: SecretStr
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 1440

    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: SecretStr
    REGISTER_INVITE_CODE: SecretStr
    VOICE_DOOR_PIN: SecretStr = SecretStr("1234")

    # 2. Microsoft SQL Server (port 1433, ODBC Driver 18)
    SQL_SERVER_HOST: str = "127.0.0.1"
    SQL_SERVER_PORT: int = 1433
    SQL_SERVER_DB: str = "SmartHomeDB"
    SQL_SERVER_USER: str = "sa"
    SQL_SERVER_PASSWORD: SecretStr
    SQL_ODBC_DRIVER: str = "ODBC Driver 18 for SQL Server"
    SQL_ENCRYPT: str = "yes"
    SQL_TRUST_SERVER_CERTIFICATE: str = "yes"

    # 3. Mosquitto MQTT & Hardware ACK
    MQTT_BROKER: str = "127.0.0.1"
    MQTT_PORT: int = 1883
    MQTT_USERNAME: str = "smarthome_mqtt"
    MQTT_PASSWORD: SecretStr
    ACK_TIMEOUT_SEC: float = 3.0

    # 4. Audio & AI Pipeline
    MAX_AUDIO_MB: float = 5.0
    MAX_AUDIO_SECONDS: float = 10.5
    NLG_MODE: str = "vit5"
    NLU_THRESHOLD: float = 0.65

    # 5. Model Artifacts Download
    MODEL_BASE_URL: str = "https://example.com/smarthome-models/v1"
    MODEL_SHA256_NLU: str = "0" * 64
    MODEL_SHA256_NLG: str = "0" * 64
    MODEL_SHA256_STT: str = "0" * 64

    # 6. Weather (with safe offline fallback)
    WEATHER_LAT: float = 10.7769
    WEATHER_LON: float = 106.7009
    WEATHER_CITY: str = "TP. Hồ Chí Minh"

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.strip().lower() == "production"

    def build_sqlalchemy_url(self, database_override: str | None = None) -> URL:
        """Tạo đối tượng SQLAlchemy URL an toàn cho Microsoft SQL Server + pyodbc."""
        return URL.create(
            drivername="mssql+pyodbc",
            username=self.SQL_SERVER_USER,
            password=self.SQL_SERVER_PASSWORD.get_secret_value(),
            host=self.SQL_SERVER_HOST,
            port=self.SQL_SERVER_PORT,
            database=database_override or self.SQL_SERVER_DB,
            query={
                "driver": self.SQL_ODBC_DRIVER,
                "Encrypt": self.SQL_ENCRYPT,
                "TrustServerCertificate": self.SQL_TRUST_SERVER_CERTIFICATE,
            },
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Trả về singleton Settings đọc từ .env."""
    return Settings()
