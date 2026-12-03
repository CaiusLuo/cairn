from pathlib import Path

import pytest

from cairn.server.config import load_server_config
from cairn.server.paths import ServerPaths


def test_precedence_paths_and_budget_do_not_depend_on_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        '[server]\nworkspace = "source"\ndata_root = "state"\nport = 9000\n[budget]\nmax_steps = 15\n[services]\nschedule = false\n'
    )
    (tmp_path / "source").mkdir()
    monkeypatch.setenv("CAIRN_PORT", "9001")
    monkeypatch.setenv("CAIRN_MAX_STEPS", "16")
    monkeypatch.chdir(tmp_path / "source")
    first = load_server_config(config, overrides={"port": 9002, "max_steps": 17})
    monkeypatch.chdir(tmp_path.parent)
    assert first == load_server_config(
        config, overrides={"port": 9002, "max_steps": 17}
    )
    assert first.port == 9002 and first.budget.max_steps == 17
    assert first.data_root == tmp_path / "state"
    assert first.worktrees_root == tmp_path / "state/worktrees"
    assert not first.services.schedule
    assert first.paths.runtime == tmp_path / "state/runtime"
    assert not first.data_root.exists()


@pytest.mark.parametrize(
    "text",
    [
        "[server]\nport = true",
        '[server]\noffline = "true"',
        '[server]\napi_key = "never-store-keys"',
        '[logging]\nlevel = "invalid"',
        '[services]\nwechat = "yes"',
        '[review]\nenabled = "yes"',
        '[review]\nweekly_enabled = "yes"',
        '[review]\ntime = "25:00"',
        '[review]\nweekly_time = "20:99"',
        '[review]\nweekly_enabled = true\nrecipient = "owner"\nweekly_time = "20:00"',
        "[review]\nweekly_enabled = true",
        '[review]\ntimezone = "Bad/Zone"',
        "[review]\nenabled = true",
        '[review]\nenabled = true\nrecipient = "owner"\naccount_id = 42',
        "[budget]\nmax_steps = 0",
        '[server]\nhost = "0.0.0.0"',
        '[secrets]\nkey = "private"',
        '[knowledge]\nenabled = "yes"',
        "[knowledge]\nchunk_overlap = 1200",
        '[knowledge]\nembedding_base_url = "ftp://example.invalid"',
        '[knowledge]\nembedding_key_env = "bad name"',
        "[knowledge]\nembedding_batch_size = 0",
        '[knowledge]\nocr_enabled = "yes"',
        "[knowledge]\nocr_dpi = 50",
        "[knowledge]\nocr_max_seconds = 0",
        "[knowledge]\nunknown_option = true",
        '[search]\nenabled = "yes"',
        '[search]\nprovider = "exa"',
        '[search]\napi_key_env = "bad name"',
        '[search]\nbase_url = "ftp://example.invalid"',
        "[search]\nmax_results = 0",
        "[search]\nmax_results = 11",
        "[search]\ntimeout_seconds = 0",
        "[search]\nunknown_option = true",
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_server_config(path)


def test_review_schedule_is_disabled_until_explicitly_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    path.write_text("")
    default = load_server_config(path)
    assert not default.review.enabled
    assert default.review.time == "20:30"
    assert not default.review.weekly_enabled
    assert default.review.weekly_time == "20:40"
    assert default.review.timezone == "Asia/Shanghai"
    assert default.review.recipient == ""

    path.write_text(
        '[review]\nenabled = true\ntime = "21:15"\ntimezone = "UTC"\n'
        'account_id = "bot-a"\nrecipient = "owner"\n'
        'weekly_enabled = true\nweekly_time = "21:30"\n'
    )
    configured = load_server_config(path)
    assert configured.review.enabled
    assert configured.review.time == "21:15"
    assert configured.review.weekly_enabled
    assert configured.review.weekly_time == "21:30"
    assert configured.review.timezone == "UTC"
    assert configured.review.account_id == "bot-a"
    assert configured.review.recipient == "owner"

    monkeypatch.setenv("CAIRN_REVIEW_WEEKLY_ENABLED", "false")
    monkeypatch.setenv("CAIRN_REVIEW_WEEKLY_TIME", "22:45")
    overridden = load_server_config(path)
    assert not overridden.review.weekly_enabled
    assert overridden.review.weekly_time == "22:45"


def test_env_data_root_wins_over_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[server]\ndata_root = "old"')
    monkeypatch.setenv("CAIRN_DATA_ROOT", str(tmp_path / "new"))
    config = load_server_config(path)
    assert config.data_root == tmp_path / "new"
    assert config.worktrees_root == tmp_path / "new/worktrees"
    monkeypatch.setenv("CAIRN_DATA_ROOT", "relative")
    with pytest.raises(ValueError, match="absolute"):
        load_server_config(path)


def test_explicit_missing_file_never_falls_back(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_server_config(tmp_path / "missing.toml")


def test_knowledge_defaults_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    path.write_text("")
    default = load_server_config(path)
    assert default.knowledge.enabled
    assert default.knowledge.embedding_model == ""
    assert default.knowledge.graph_enabled
    assert default.knowledge.chunk_chars == 1200
    assert default.knowledge.chunk_overlap == 150
    assert default.knowledge.max_upload_bytes == 25 * 1024 * 1024
    assert not default.knowledge.ocr_enabled
    assert default.knowledge.ocr_max_pages == 30
    assert default.knowledge.ocr_dpi == 200
    assert default.knowledge.ocr_max_seconds == 120
    assert (
        default.knowledge.embedding_base_url
        == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    path.write_text(
        "[knowledge]\n"
        'embedding_model = "qwen3.7-text-embedding-flash"\n'
        "embedding_dims = 1024\n"
        "graph_enabled = false\n"
        "ocr_enabled = true\n"
        "ocr_max_pages = 3\n"
        "ocr_dpi = 150\n"
        "ocr_max_seconds = 30\n"
    )
    configured = load_server_config(path)
    assert configured.knowledge.embedding_model == "qwen3.7-text-embedding-flash"
    assert configured.knowledge.embedding_dims == 1024
    assert not configured.knowledge.graph_enabled
    assert configured.knowledge.ocr_enabled
    assert configured.knowledge.ocr_max_pages == 3
    assert configured.knowledge.ocr_dpi == 150
    assert configured.knowledge.ocr_max_seconds == 30

    monkeypatch.setenv("CAIRN_KNOWLEDGE_GRAPH_ENABLED", "true")
    monkeypatch.setenv("CAIRN_KNOWLEDGE_CHUNK_CHARS", "2000")
    monkeypatch.setenv("CAIRN_KNOWLEDGE_OCR_ENABLED", "false")
    monkeypatch.setenv("CAIRN_KNOWLEDGE_OCR_DPI", "180")
    overridden = load_server_config(path)
    assert overridden.knowledge.graph_enabled
    assert overridden.knowledge.chunk_chars == 2000
    assert not overridden.knowledge.ocr_enabled
    assert overridden.knowledge.ocr_dpi == 180


def test_search_is_off_by_default_and_accepts_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    path.write_text("")
    default = load_server_config(path)
    assert not default.search.enabled
    assert default.search.provider == "tavily"
    assert default.search.api_key_env == "TAVILY_API_KEY"
    assert default.search.base_url == "https://api.tavily.com"
    assert default.search.timeout_seconds == 15.0
    assert default.search.max_results == 8
    assert default.search.max_read_chars == 12_000
    assert default.search.max_calls_per_turn == 6
    assert default.search.cache_ttl_seconds == 1_800

    path.write_text(
        "[search]\n"
        "enabled = true\n"
        'base_url = "http://127.0.0.1:9999/"\n'
        "timeout_seconds = 30\n"
        "max_results = 4\n"
        "max_read_chars = 4000\n"
        "max_calls_per_turn = 2\n"
        "cache_ttl_seconds = 0\n"
    )
    configured = load_server_config(path)
    assert configured.search.enabled
    assert configured.search.base_url == "http://127.0.0.1:9999/"
    assert configured.search.timeout_seconds == 30.0
    assert configured.search.max_results == 4
    assert configured.search.max_read_chars == 4000
    assert configured.search.max_calls_per_turn == 2
    assert configured.search.cache_ttl_seconds == 0

    monkeypatch.setenv("CAIRN_SEARCH_ENABLED", "false")
    monkeypatch.setenv("CAIRN_SEARCH_MAX_RESULTS", "6")
    overridden = load_server_config(path)
    assert not overridden.search.enabled
    assert overridden.search.max_results == 6

    monkeypatch.setenv("CAIRN_SEARCH_MAX_RESULTS", "many")
    with pytest.raises(ValueError, match=r"search\.max_results"):
        load_server_config(path)


@pytest.mark.parametrize("location", ["workspace", "worktrees", "symlink"])
def test_host_state_cannot_overlap_writable_roots(
    tmp_path: Path, location: str
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    data = source / "state" if location == "workspace" else tmp_path / "state"
    trees = data / "runtime/tasks" if location == "worktrees" else data / "worktrees"
    if location == "symlink":
        data.mkdir()
        (data / "runtime").symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError):
        ServerPaths(source, data, trees)


def test_explicit_data_root_does_not_evaluate_unused_xdg_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", "invalid-relative-unused-default")
    config = load_server_config(overrides={"data_root": tmp_path / "selected"})
    assert config.data_root == tmp_path / "selected"


def test_host_policy_symlink_is_rejected_even_when_target_is_outside(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "provider.json"
    target.write_text("{}")
    link = source / "provider-link.json"
    link.symlink_to(target)
    config = load_server_config(
        overrides={"workspace": source, "provider_approval": link}
    )
    assert config.provider_approval is not None
    with pytest.raises(ValueError, match="Host configuration"):
        config.paths.protect_policy(config.provider_approval)
