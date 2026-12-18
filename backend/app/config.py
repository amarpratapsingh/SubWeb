from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT / "backend" / ".env")


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SUBWEB_DATA_DIR", str(DATA_DIR)))
    )
    db_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SUBWEB_DB_PATH", str(DATA_DIR / "subweb.db"))
        )
    )
    client_secrets_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "YOUTUBE_CLIENT_SECRETS",
                str(DATA_DIR / "client_secrets.json"),
            )
        )
    )
    token_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("YOUTUBE_TOKEN_PATH", str(DATA_DIR / "token.json"))
        )
    )
    frontend_origin: str = field(
        default_factory=lambda: os.getenv("SUBWEB_FRONTEND_ORIGIN", "http://localhost:5173")
    )
    redirect_uri: str = field(
        default_factory=lambda: os.getenv(
            "YOUTUBE_REDIRECT_URI", "http://localhost:8000/api/auth/callback"
        )
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
        )
    )
    subscription_poll_seconds: int = field(
        default_factory=lambda: int(os.getenv("SUBSCRIPTION_POLL_SECONDS", "300"))
    )
    video_refresh_seconds: int = field(
        default_factory=lambda: int(os.getenv("VIDEO_REFRESH_SECONDS", "1800"))
    )
    videos_per_channel: int = field(
        default_factory=lambda: int(os.getenv("VIDEOS_PER_CHANNEL", "25"))
    )
    liked_videos_limit: int = field(
        default_factory=lambda: int(os.getenv("LIKED_VIDEOS_LIMIT", "200"))
    )
    default_top_k: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "12"))
    )
    default_link_threshold: float = field(
        default_factory=lambda: float(os.getenv("DEFAULT_LINK_THRESHOLD", "0.35"))
    )
    fetch_transcripts: bool = field(
        default_factory=lambda: os.getenv("FETCH_TRANSCRIPTS", "true").lower()
        in {"1", "true", "yes"}
    )
    allow_insecure_local_oauth: bool = field(
        default_factory=lambda: os.getenv("SUBWEB_INSECURE_OAUTH", "true").lower()
        in {"1", "true", "yes"}
    )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
