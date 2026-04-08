"""
Central configuration — all settings sourced from environment variables.
In Azure, these are injected via Container Apps environment configuration,
with secrets pulled from Azure Key Vault via managed identity.
"""
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = "VectorAlpha"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    secret_key: SecretStr = Field(..., description="JWT signing key")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    log_level: str = "INFO"
    correlation_id_header_name: str = "X-Correlation-ID"

    # ── Database ─────────────────────────────────────────────────────────────
    postgres_dsn: SecretStr = Field(
        ...,
        description="PostgreSQL connection string (via Key Vault in Azure)"
    )
    cosmos_endpoint: str = ""
    cosmos_key: SecretStr = SecretStr("")
    cosmos_database: str = "algotrade"

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: SecretStr = Field(
        default=SecretStr("redis://localhost:6379"),
        description="Redis connection URL"
    )
    redis_market_data_channel: str = "market_data"

    # ── Azure ─────────────────────────────────────────────────────────────────
    azure_service_bus_connection: SecretStr = SecretStr("")
    azure_storage_connection: SecretStr = SecretStr("")
    azure_storage_container_backtests: str = "backtest-artifacts"
    azure_key_vault_url: str = ""
    applicationinsights_connection: SecretStr = SecretStr("")

    # ── Alerting ──────────────────────────────────────────────────────────────
    alerting_enabled: bool = True
    alert_webhook_url: SecretStr = SecretStr("")
    alert_sms_enabled: bool = False
    alert_sms_provider: Literal["azure_communication_services"] = "azure_communication_services"
    alert_sms_to: str = ""
    alert_sms_from: str = ""
    alert_cooldown_seconds: int = 300
    alert_request_timeout_seconds: float = 5.0
    acs_connection_string: SecretStr = Field(default=SecretStr(""), validation_alias="ACS_CONNECTION_STRING")
    azure_communication_services_connection_string: SecretStr = SecretStr("")

    # ── Alpaca (Algo Trader Plus) ─────────────────────────────────────────────
    # Keys are stored in Key Vault; these env vars reference the vault secret names
    alpaca_api_key: SecretStr = SecretStr("")
    alpaca_api_secret: SecretStr = SecretStr("")
    alpaca_paper_api_key: SecretStr = SecretStr("")
    alpaca_paper_api_secret: SecretStr = SecretStr("")
    alpaca_base_url: str = "https://api.alpaca.markets"
    alpaca_paper_base_url: str = "https://paper-api.alpaca.markets"
    alpaca_data_url: str = "https://data.alpaca.markets"
    alpaca_stream_url: str = "wss://stream.data.alpaca.markets/v2"
    alpaca_crypto_stream_url: str = "wss://stream.data.alpaca.markets/v1beta3/crypto/us"
    alpaca_news_stream_url: str = "wss://stream.data.alpaca.markets/v1beta1/news"
    # Alpaca Algo Trader Plus includes SIP feed (full market data)
    alpaca_feed: Literal["sip", "iex"] = "sip"

    # ── Polygon.io (supplemental/failover) ────────────────────────────────────
    polygon_api_key: SecretStr = SecretStr("")
    polygon_base_url: str = "https://api.polygon.io"
    polygon_ws_url: str = "wss://socket.polygon.io"

    # ── Coinbase Advanced Trade (crypto) ─────────────────────────────────────
    coinbase_api_key: SecretStr = SecretStr("")
    coinbase_api_secret: SecretStr = SecretStr("")
    coinbase_base_url: str = "https://api.coinbase.com"
    coinbase_ws_url: str = "wss://advanced-trade-ws.coinbase.com"

    # ── Internal services ─────────────────────────────────────────────────────
    ai_service_url: str = "http://ai-service:8003"

    # ── Anthropic / Claude ────────────────────────────────────────────────────
    anthropic_api_key: SecretStr = SecretStr("")
    ai_model_analysis: str = "claude-sonnet-4-6"
    ai_model_fast: str = "claude-haiku-4-5-20251001"
    ai_max_tokens: int = 4096
    ai_recommendation_cooldown_minutes: int = 60
    ai_max_recommendations_per_day: int = 10

    # ── Feature flags ─────────────────────────────────────────────────────────
    live_trading_enabled: bool = False   # Disabled by default — must be explicitly enabled
    live_runtime_worker_enabled: bool = True
    crypto_enabled: bool = True
    ai_auto_apply_enabled: bool = False  # AI never auto-applies without explicit opt-in
    news_sentiment_enabled: bool = True
    level2_enabled: bool = True

    # ── Performance ───────────────────────────────────────────────────────────
    backtest_max_workers: int = 4
    backtest_task_queue_enabled: bool = False
    backtest_task_queue_name: str = "backtests"
    backtest_task_queue_timeout_seconds: int = 1800
    backtest_task_poll_interval_seconds: float = 0.5
    ws_reconnect_max_retries: int = 10
    ws_reconnect_base_delay_seconds: float = 1.0
    ws_reconnect_max_delay_seconds: float = 60.0
    stale_data_threshold_seconds: float = 30.0
    live_runtime_poll_interval_seconds: float = 60.0
    portfolio_reporting_timezone: str = "America/Chicago"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "case_sensitive": False, "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
