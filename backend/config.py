# backend/config.py
"""
Configuration management for TCS BaNCS API Cookbook
Every field can be set from the environment (or a local .env) under its upper-case name.
"""

from typing import List, Any
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator

class Settings(BaseSettings):
    """Application settings"""

    app_name: str = "TCS BaNCS API MCP Server"
    app_version: str = "1.0.0"
    debug: bool = False
    api_base_url: str = "https://demoapps.tcsbancs.com"  # BaNCS API base URL
    api_port: int = 7600

    # BaNCS headers
    bancs_entity: str = "GPRDTTSTOU"
    bancs_user_id: str = "1"
    bancs_language_code: str = "1"  # 1 = English
    # Calls that reach the bank need the visitor's BaNCS access token (Accesstoken header)
    bancs_token_required: bool = False

    cors_origins: List[str] = ["http://localhost:7500", "http://localhost:7600",
                               "http://127.0.0.1:7500", "http://127.0.0.1:7600"]
    cors_allow_credentials: bool = True

    search_threshold: int = 60  # minimum fuzzy score for search results
    mcp_enabled: bool = True
    hoppscotch_enabled: bool = True  # read by /health; was only ever set by .env, so it crashed without one (Docker)

    rag_enabled: bool = False
    rag_embedding_model: str = "BAAI/bge-small-en-v1.5"

    @field_validator('cors_origins', mode='before')
    @classmethod
    def parse_list(cls, v: Any) -> List[str]:
        """A comma-separated string from the environment, or a list."""
        if isinstance(v, str):
            return [item.strip() for item in v.split(',') if item.strip()]
        return v

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow",
        env_nested_delimiter="__"
    )

# The image has no .env (.dockerignore); the VM's settings come from compose's environment.
settings = Settings()
