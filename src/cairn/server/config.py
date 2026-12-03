"""Small TOML bootstrap configuration, shared by Server and remote-only CLI."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from cairn.agent.budget import DEFAULT_MAX_STEPS, RunBudget
from cairn.knowledge.documents import MAX_DOCUMENT_TEXT_CHARS
from cairn.knowledge.embeddings import (
    DEFAULT_EMBEDDING_BASE_URL,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    MAX_VECTOR_DIMS,
)
from cairn.server.paths import ServerPaths, default_data_root

DEFAULT_CONFIG = Path("/etc/cairn/config.toml")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True, slots=True)
class Services:
    wechat: bool = True
    schedule: bool = True
    memory: bool = True


DEFAULT_SERVICES = Services()


@dataclass(frozen=True, slots=True)
class KnowledgeConfig:
    enabled: bool = True
    # Empty embedding_model disables vectors; lexical search still works.
    embedding_model: str = ""
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL
    # Empty key env reuses the approved provider key when endpoints match.
    embedding_key_env: str = ""
    embedding_dims: int = 0  # 0 discovers the provider's dimension
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    graph_enabled: bool = True
    max_upload_bytes: int = 25 * 1024 * 1024
    chunk_chars: int = 1200
    chunk_overlap: int = 150
    max_chunks: int = 400
    extraction_max_chars: int = 2_000_000
    max_pdf_pages: int = 500
    # Scanned PDF pages only; the optional OCR extra must be installed.
    ocr_enabled: bool = False
    ocr_max_pages: int = 30
    ocr_dpi: int = 200
    ocr_max_seconds: int = 120
    graph_max_chunks: int = 12
    graph_max_chars: int = 12_000


DEFAULT_KNOWLEDGE = KnowledgeConfig()
_KNOWLEDGE_BOOLS = frozenset({"enabled", "graph_enabled", "ocr_enabled"})
_KNOWLEDGE_STRINGS = frozenset(
    {"embedding_model", "embedding_base_url", "embedding_key_env"}
)
_KNOWLEDGE_INTS = {
    "embedding_dims": (0, MAX_VECTOR_DIMS),
    "embedding_batch_size": (1, 512),
    "max_upload_bytes": (1, 100 * 1024 * 1024),
    "chunk_chars": (64, 20_000),
    "chunk_overlap": (0, 19_999),
    "max_chunks": (1, 2_000),
    "extraction_max_chars": (1_000, MAX_DOCUMENT_TEXT_CHARS),
    "max_pdf_pages": (1, 5_000),
    "ocr_max_pages": (0, 500),
    "ocr_dpi": (72, 300),
    "ocr_max_seconds": (1, 3_600),
    "graph_max_chunks": (1, 100),
    "graph_max_chars": (100, 100_000),
}


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Opt-in public web search and page reading through Tavily."""

    enabled: bool = False
    provider: str = "tavily"
    # Names the host environment variable holding the provider key. The value
    # itself is never stored in this file or returned to a client.
    api_key_env: str = "TAVILY_API_KEY"
    base_url: str = "https://api.tavily.com"
    timeout_seconds: float = 15.0
    max_results: int = 8
    max_read_chars: int = 12_000
    max_calls_per_turn: int = 6
    cache_ttl_seconds: int = 1_800


DEFAULT_SEARCH = SearchConfig()
_SEARCH_BOOLS = frozenset({"enabled"})
_SEARCH_STRINGS = frozenset({"provider", "api_key_env", "base_url"})
_SEARCH_INTS = {
    "max_results": (1, 10),
    "max_read_chars": (500, 200_000),
    "max_calls_per_turn": (1, 20),
    "cache_ttl_seconds": (0, 86_400),
}
_SEARCH_FLOATS = {"timeout_seconds": (1.0, 120.0)}


@dataclass(frozen=True, slots=True)
class ReviewConfig:
    enabled: bool = False
    time: str = "20:30"
    # Weekly generation is independent of the daily schedule and of WeChat
    # login. It summarizes the seven daily windows ending at Sunday's cutoff.
    weekly_enabled: bool = False
    weekly_time: str = "20:40"
    timezone: str = "Asia/Shanghai"
    # Host authorization for proactive WeChat delivery. ``recipient`` is the
    # WeChat user ID that may receive scheduled reviews; it is never inferred
    # from whichever account happens to be logged in at send time.
    account_id: str = ""
    recipient: str = ""


DEFAULT_REVIEW = ReviewConfig()
_REVIEW_TIME = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


@dataclass(frozen=True, slots=True)
class Logging:
    level: str = "info"
    access_log: bool = True


@dataclass(frozen=True, slots=True)
class ServerConfig:
    config_file: Path | None
    workspace: Path | None
    data_root: Path
    worktrees_root: Path
    database_url: str = "postgresql:///cairn"
    database_namespace: str = "cairn"
    host: str = "127.0.0.1"
    port: int = 8777
    web_root: Path | None = None
    provider_approval: Path | None = None
    offline: bool = False
    allow_shell: bool = False
    allow_network: bool = False
    budget: RunBudget = field(
        default_factory=lambda: RunBudget(
            DEFAULT_MAX_STEPS, max_seconds=900, max_stagnant_steps=12
        )
    )
    services: Services = field(default_factory=Services)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    logging: Logging = field(default_factory=Logging)

    @property
    def paths(self) -> ServerPaths:
        if self.workspace is None:
            raise ValueError("Set server.workspace, CAIRN_WORKSPACE or --workspace")
        return ServerPaths(self.workspace, self.data_root, self.worktrees_root)

    @property
    def url(self) -> str:
        host = "[::1]" if self.host == "::1" else self.host
        return f"http://{host}:{self.port}"


def _boolean(value: str) -> bool:
    if value.lower() not in {"true", "false", "1", "0", "on", "off"}:
        raise ValueError("Expected a boolean (true/false)")
    return value.lower() in {"true", "1", "on"}


def _path(value: Any, base: Path | None, name: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a nonempty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        if base is None:
            raise ValueError(f"{name} in CLI/environment must be absolute")
        path = base / path
    return path.resolve()


def _policy_path(value: Any, base: Path | None, name: str) -> Path | None:
    """Keep host policy paths unresolved so a symlink cannot hide its location."""
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a nonempty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        if base is None:
            raise ValueError(f"{name} in CLI/environment must be absolute")
        path = base / path
    return path.absolute()


def load_server_config(
    path: Path | None = None, *, overrides: dict[str, Any] | None = None
) -> ServerConfig:
    """Explicit CLI > environment > TOML > defaults; no writes or secret loading.

    TOML paths are relative to that file. CLI/env paths must be absolute.
    The absent default file is optional; an explicitly selected file is required.
    """
    explicit = path is not None or "CAIRN_CONFIG" in os.environ
    chosen: Path | None = path or Path(
        os.environ.get("CAIRN_CONFIG", str(DEFAULT_CONFIG))
    )
    chosen = _policy_path(chosen, None, "config")
    assert chosen is not None
    if explicit or chosen.exists():
        if chosen.stat().st_size > 65536:
            raise ValueError("Server configuration exceeds 64 KiB")
        text = chosen.read_text()
    else:
        chosen = None
        text = ""
    return parse_server_config(text, path=chosen, overrides=overrides)


def parse_server_config(
    text: str,
    *,
    path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ServerConfig:
    """Validate a prospective host config before publishing it to disk."""
    chosen = _policy_path(path, None, "config") if path is not None else None
    if len(text.encode()) > 65536:
        raise ValueError("Server configuration exceeds 64 KiB")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        raise ValueError("Invalid Server TOML configuration") from None
    sections = {
        "server",
        "database",
        "budget",
        "services",
        "review",
        "knowledge",
        "search",
        "logging",
    }
    if set(data) - sections or any(not isinstance(v, dict) for v in data.values()):
        raise ValueError(
            "Expected only [server], [database], [budget], [services], "
            "[review], [knowledge], [search], [logging]"
        )
    server_fields = {
        "workspace",
        "data_root",
        "worktrees_root",
        "host",
        "port",
        "web_root",
        "provider_approval",
        "offline",
        "allow_shell",
        "allow_network",
    }
    budget_fields = {f.name for f in fields(RunBudget)}
    allowed = {
        "server": server_fields,
        "database": {"url", "namespace"},
        "budget": budget_fields,
        "services": {f.name for f in fields(Services)},
        "review": {f.name for f in fields(ReviewConfig)},
        "knowledge": {f.name for f in fields(KnowledgeConfig)},
        "search": {f.name for f in fields(SearchConfig)},
        "logging": {f.name for f in fields(Logging)},
    }
    for section, names in allowed.items():
        unknown = set(data.get(section, {})) - names
        if unknown:
            raise ValueError(f"Unknown {section} keys: {', '.join(sorted(unknown))}")
    values: dict[str, Any] = {
        "workspace": None,
        "host": "127.0.0.1",
        "port": 8777,
        "offline": False,
        "allow_shell": False,
        "allow_network": False,
    }
    path_fields = {
        "workspace",
        "data_root",
        "worktrees_root",
        "web_root",
        "provider_approval",
    }
    config_base = chosen.resolve().parent if chosen else None
    for key, value in data.get("server", {}).items():
        values[key] = (
            _policy_path(value, config_base, key)
            if key == "provider_approval"
            else _path(value, config_base, key)
            if key in path_fields
            else value
        )
    bool_fields = {"offline", "allow_shell", "allow_network"}
    for key in server_fields:
        env = os.environ.get("CAIRN_" + key.upper())
        if env is not None:
            values[key] = (
                _path(env, None, key)
                if key in path_fields
                else _boolean(env)
                if key in bool_fields
                else int(env)
                if key == "port"
                else env
            )
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    if set(overrides) - (server_fields | budget_fields):
        raise ValueError("Unknown Server CLI override")
    for key in server_fields & overrides.keys():
        value = overrides[key]
        values[key] = (
            _policy_path(value, None, key)
            if key == "provider_approval"
            else _path(value, None, key)
            if key in path_fields
            else value
        )
    database_group = dict(data.get("database", {}))
    for key, env in (
        ("url", os.environ.get("CAIRN_DATABASE_URL")),
        ("namespace", os.environ.get("CAIRN_DATABASE_NAMESPACE")),
    ):
        if env is not None:
            database_group[key] = env
    for key, value in database_group.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"database.{key} must be a nonempty string")
    values["database_url"] = database_group.get("url", "postgresql:///cairn").strip()
    values["database_namespace"] = database_group.get("namespace", "cairn").strip()
    if "data_root" not in values:
        values["data_root"] = default_data_root()
    values.setdefault("worktrees_root", values["data_root"] / "worktrees")
    for key in bool_fields:
        if type(values[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if not isinstance(values["host"], str) or values["host"] not in LOOPBACK_HOSTS:
        raise ValueError(
            "Server host must be loopback; use an authenticated reverse proxy"
        )
    if type(values["port"]) is not int or not 1 <= values["port"] <= 65535:
        raise ValueError("Server port must be between 1 and 65535")
    budget: dict[str, Any] = {
        "max_steps": DEFAULT_MAX_STEPS,
        "max_seconds": 900.0,
        "max_stagnant_steps": 12,
    }
    budget.update(data.get("budget", {}))
    for key in budget_fields:
        env = os.environ.get("CAIRN_" + key.upper())
        if env is not None:
            budget[key] = (
                int(env)
                if key in {"max_steps", "max_tokens", "max_stagnant_steps"}
                else float(env)
            )
        if key in overrides:
            budget[key] = overrides[key]
    groups: dict[str, Any] = {}
    for section in ("services", "logging"):
        group = dict(data.get(section, {}))
        for key in allowed[section]:
            env = os.environ.get("CAIRN_" + section.upper() + "_" + key.upper())
            if env is not None:
                group[key] = env if key == "level" else _boolean(env)
        for key, value in group.items():
            if key != "level" and type(value) is not bool:
                raise ValueError(f"{section}.{key} must be boolean")
        groups[section] = (
            Services(**group) if section == "services" else Logging(**group)
        )
    if not isinstance(groups["logging"].level, str) or groups["logging"].level not in {
        "critical",
        "error",
        "warning",
        "info",
        "debug",
        "trace",
    }:
        raise ValueError("Invalid logging.level")
    review_group = dict(data.get("review", {}))
    for key in allowed["review"]:
        env = os.environ.get("CAIRN_REVIEW_" + key.upper())
        if env is not None:
            review_group[key] = (
                _boolean(env) if key in {"enabled", "weekly_enabled"} else env
            )
    if type(review_group.get("enabled", False)) is not bool:
        raise ValueError("review.enabled must be boolean")
    if type(review_group.get("weekly_enabled", False)) is not bool:
        raise ValueError("review.weekly_enabled must be boolean")
    daily_time = review_group.get("time", "20:30")
    if not isinstance(daily_time, str) or not _REVIEW_TIME.fullmatch(daily_time):
        raise ValueError("review.time must be HH:MM")
    weekly_time = review_group.get("weekly_time", "20:40")
    if not isinstance(weekly_time, str) or not _REVIEW_TIME.fullmatch(weekly_time):
        raise ValueError("review.weekly_time must be HH:MM")
    weekly_enabled = review_group.get("weekly_enabled", False)
    if weekly_enabled and weekly_time <= daily_time:
        # The weekly window ends at the daily cutoff; running earlier would
        # summarize a period whose daily review has not happened yet.
        raise ValueError("review.weekly_time must be later than review.time")
    review_timezone = review_group.get("timezone", "Asia/Shanghai")
    if not isinstance(review_timezone, str) or not review_timezone.strip():
        raise ValueError("review.timezone must not be blank")
    try:
        ZoneInfo(review_timezone.strip())
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("review.timezone is unknown") from None
    review_account = review_group.get("account_id", "")
    review_recipient = review_group.get("recipient", "")
    for name, value in (
        ("account_id", review_account),
        ("recipient", review_recipient),
    ):
        if not isinstance(value, str):
            raise ValueError(f"review.{name} must be a string")
        if len(value.strip()) > 200:
            raise ValueError(f"review.{name} is too long")
    review_account = review_account.strip()
    review_recipient = review_recipient.strip()
    enabled = review_group.get("enabled", False)
    if (enabled or weekly_enabled) and not review_recipient:
        raise ValueError(
            "review.recipient is required when a review schedule is enabled"
        )
    review = ReviewConfig(
        enabled=enabled,
        time=daily_time,
        weekly_enabled=weekly_enabled,
        weekly_time=weekly_time,
        timezone=review_timezone.strip(),
        account_id=review_account,
        recipient=review_recipient,
    )
    knowledge_group = dict(data.get("knowledge", {}))
    for key in allowed["knowledge"]:
        env = os.environ.get("CAIRN_KNOWLEDGE_" + key.upper())
        if env is None:
            continue
        if key in _KNOWLEDGE_BOOLS:
            knowledge_group[key] = _boolean(env)
        elif key in _KNOWLEDGE_INTS:
            try:
                knowledge_group[key] = int(env)
            except ValueError:
                raise ValueError(f"knowledge.{key} must be an integer") from None
        else:
            knowledge_group[key] = env
    for key in allowed["knowledge"]:
        knowledge_group.setdefault(key, getattr(DEFAULT_KNOWLEDGE, key))
    for key in _KNOWLEDGE_BOOLS:
        value = knowledge_group.get(key, getattr(DEFAULT_KNOWLEDGE, key))
        if type(value) is not bool:
            raise ValueError(f"knowledge.{key} must be boolean")
    for key in _KNOWLEDGE_STRINGS:
        value = knowledge_group.get(key, getattr(DEFAULT_KNOWLEDGE, key))
        if not isinstance(value, str):
            raise ValueError(f"knowledge.{key} must be a string")
        knowledge_group[key] = value.strip()
    for key, (low, high) in _KNOWLEDGE_INTS.items():
        value = knowledge_group.get(key, getattr(DEFAULT_KNOWLEDGE, key))
        if type(value) is not int or not low <= value <= high:
            raise ValueError(
                f"knowledge.{key} must be an integer between {low} and {high}"
            )
    if knowledge_group["chunk_overlap"] >= knowledge_group["chunk_chars"]:
        raise ValueError(
            "knowledge.chunk_overlap must be smaller than knowledge.chunk_chars"
        )
    base_url = knowledge_group["embedding_base_url"]
    if base_url and not base_url.startswith(("http://", "https://")):
        raise ValueError("knowledge.embedding_base_url must be an HTTP(S) URL")
    key_env = knowledge_group["embedding_key_env"]
    if key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
        raise ValueError(
            "knowledge.embedding_key_env must be an environment variable name"
        )
    knowledge = KnowledgeConfig(**knowledge_group)
    search_group = dict(data.get("search", {}))
    for key in allowed["search"]:
        env = os.environ.get("CAIRN_SEARCH_" + key.upper())
        if env is None:
            continue
        if key in _SEARCH_BOOLS:
            search_group[key] = _boolean(env)
        elif key in _SEARCH_INTS:
            try:
                search_group[key] = int(env)
            except ValueError:
                raise ValueError(f"search.{key} must be an integer") from None
        elif key in _SEARCH_FLOATS:
            try:
                search_group[key] = float(env)
            except ValueError:
                raise ValueError(f"search.{key} must be a number") from None
        else:
            search_group[key] = env
    for key in allowed["search"]:
        search_group.setdefault(key, getattr(DEFAULT_SEARCH, key))
    for key in _SEARCH_BOOLS:
        if type(search_group[key]) is not bool:
            raise ValueError(f"search.{key} must be boolean")
    for key in _SEARCH_STRINGS:
        value = search_group[key]
        if not isinstance(value, str):
            raise ValueError(f"search.{key} must be a string")
        search_group[key] = value.strip()
    for key, (low, high) in _SEARCH_INTS.items():
        value = search_group[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(
                f"search.{key} must be an integer between {low} and {high}"
            )
    for key, (minimum, maximum) in _SEARCH_FLOATS.items():
        value = search_group[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"search.{key} must be a number between {minimum:g} and {maximum:g}"
            )
        if not minimum <= float(value) <= maximum:
            raise ValueError(
                f"search.{key} must be a number between {minimum:g} and {maximum:g}"
            )
        search_group[key] = float(value)
    if search_group["provider"] != "tavily":
        raise ValueError("search.provider must be tavily")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", search_group["api_key_env"]):
        raise ValueError("search.api_key_env must be an environment variable name")
    if not search_group["base_url"].startswith(("http://", "https://")):
        raise ValueError("search.base_url must be an HTTP(S) URL")
    search = SearchConfig(**search_group)
    return ServerConfig(
        config_file=chosen,
        **values,
        budget=RunBudget(**budget),
        review=review,
        knowledge=knowledge,
        search=search,
        **groups,
    )
