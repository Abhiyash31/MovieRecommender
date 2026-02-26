import os
from dataclasses import dataclass, field
from pathlib import Path

_APP_DIR = Path(__file__).parent
_DEFAULT_DB_URL = f"sqlite:///{_APP_DIR / 'app.db'}"


@dataclass
class Settings:
    # override with .env vars later
    database_url: str = field(default_factory = lambda: os.environ.get("DATABASE_URL", _DEFAULT_DB_URL))

    min_user_ratings: int = 5
    min_item_ratings: int = 5
    rating_min: float = 0.5
    rating_max: float = 5.0

    min_overlap_users: int = 3
    alpha_user: float = 10.0
    k_user: int = 40
    min_similarity: float = 0.0

    min_overlap_items: int = 3
    alpha_item: float = 10.0
    k_item: int = 40
    
    token_expire_hours: int = 24
    secret_key: str = field(default_factory = lambda: os.environ.get("SECRET_KEY", "dev-secret-key-change-in-prod"))


settings = Settings()
