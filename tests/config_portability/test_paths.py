"""Synthetic path contracts: no real dotenv loading, secrets, models or network."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src/contextvoice/config.py"
spec = importlib.util.spec_from_file_location(
    "portability_probe", ROOT / "scripts/config_portability.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def source(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname='contextvoice'\n")
    module = root / "src/contextvoice/config.py"
    module.parent.mkdir(parents=True)
    return module


def worktree(tmp_path, absolute=False):
    main = tmp_path / "main with spaces"
    source(main)
    admin = main / ".git/worktrees/worker"
    admin.mkdir(parents=True)
    module = source(tmp_path / "worker with spaces")
    gitdir = str(admin) if absolute else os.path.relpath(admin, module.parents[2])
    (module.parents[2] / ".git").write_text(f"gitdir: {gitdir}\n")
    common = str(main / ".git") if absolute else "../.."
    (admin / "commondir").write_text(common + "\n")
    return main, module, admin


def execute_config(monkeypatch, module_file, env):
    """Execute the actual shared source with fake env, loader and mkdir."""
    calls = []
    directories = []
    dotenv = ModuleType("dotenv")
    dotenv.load_dotenv = lambda path, **kwargs: calls.append((path, kwargs))
    monkeypatch.setitem(sys.modules, "dotenv", dotenv)
    monkeypatch.setattr(os, "environ", dict(env))
    monkeypatch.setattr(Path, "mkdir", lambda path, **kwargs: directories.append(path))
    namespace = {"__file__": str(module_file), "__name__": "isolated_config"}
    # Trusted repository source, executed only with stubbed dotenv and storage.
    exec(compile(CONFIG.read_text(encoding="utf-8"), str(module_file), "exec"), namespace)  # noqa: S102
    return namespace, calls, directories


@pytest.mark.parametrize("route", ["absolute", "relative", "missing", "empty"])
def test_actual_explicit_env_passed_verbatim(monkeypatch, tmp_path, route):
    module = source(tmp_path / "checkout")
    paths = {
        "absolute": str(tmp_path / "absent.env"),
        "relative": "absent.env",
        "missing": str(tmp_path / "missing/absent.env"),
        "empty": "",
    }
    value = paths[route]
    _, calls, _ = execute_config(monkeypatch, module, {"CONTEXTVOICE_ENV": value})
    assert calls == [(value, {})]  # default load_dotenv override=False preserved


def test_actual_default_is_literal_not_relocated_source(monkeypatch, tmp_path):
    module = source(tmp_path / "relocated")
    config, calls, _ = execute_config(monkeypatch, module, {})
    literal = probe.current_literal_root(CONFIG)
    assert literal is not None
    assert config["REPO_MAIN"] == Path(literal)
    assert calls == [(Path(literal) / ".env", {})]
    assert calls[0][0] != module.parents[2] / ".env"


@pytest.mark.parametrize("layout", ["checkout", "worktree", "wheel"])
def test_actual_main_worker_and_wheel_explicit_shared_route(monkeypatch, tmp_path, layout):
    if layout == "worktree":
        _, module, _ = worktree(tmp_path)
    elif layout == "checkout":
        module = source(tmp_path / "main")
    else:
        module = tmp_path / "target/Lib/site-packages/contextvoice/config.py"
    shared = str(tmp_path / "authorized-main/absent-shared.env")
    monkeypatch.chdir(tmp_path)
    _, calls, _ = execute_config(monkeypatch, module, {"CONTEXTVOICE_ENV": shared})
    assert calls == [(shared, {})]


@pytest.mark.xfail(strict=True, reason="lead-owned config still uses a personal literal root")
@pytest.mark.parametrize("layout", ["checkout", "worktree", "wheel"])
def test_desired_actual_default_portability(monkeypatch, tmp_path, layout):
    if layout == "worktree":
        main, module, _ = worktree(tmp_path)
        expected = main / ".env"
    elif layout == "checkout":
        module = source(tmp_path / "relocated")
        expected = module.parents[2] / ".env"
    else:
        module = tmp_path / "venv/Lib/site-packages/contextvoice/config.py"
        expected = tmp_path / ".env"
    monkeypatch.chdir(tmp_path)
    _, calls, _ = execute_config(monkeypatch, module, {})
    assert calls == [(expected, {})]


def test_real_dotenv_absent_explicit_path_does_not_search(monkeypatch, tmp_path):
    from dotenv import load_dotenv
    from dotenv import main as dotenv_main

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit absent path must not search for another env")

    monkeypatch.setattr(dotenv_main, "find_dotenv", forbidden)
    monkeypatch.setattr(os, "environ", {})
    assert load_dotenv(tmp_path / "absent.env") is False
    assert not os.environ


@pytest.mark.parametrize("override", [False, True])
def test_actual_storage_and_cache_contract(monkeypatch, tmp_path, override):
    env = {"CONTEXTVOICE_ENV": str(tmp_path / "absent.env")}
    if override:
        env.update(CONTEXTVOICE_DATA=str(tmp_path / "data"), HF_HOME="existing-cache")
    config, _, directories = execute_config(monkeypatch, CONFIG, env)
    data = tmp_path / "data" if override else Path(r"D:\contextvoice-data")
    assert config["DATA_ROOT"] == data
    assert directories == [data / name for name in ("models", "datasets", "runs", "locks")]
    assert os.environ["HF_HOME"] == ("existing-cache" if override else str(data / "hf_cache"))
    for key, name in (
        ("TORCH_HOME", "torch_cache"),
        ("XDG_CACHE_HOME", "cache"),
        ("NUMBA_CACHE_DIR", "numba_cache"),
    ):
        assert os.environ[key] == str(data / name)


def test_proposal_checkout_and_archive_ignore_cwd(tmp_path):
    module = source(tmp_path / "checkout")
    cwd = tmp_path / "unrelated"
    assert probe.proposed_env(module, cwd, {}) == module.parents[2] / ".env"
    (module.parents[2] / ".git").mkdir()
    assert probe.proposed_env(module, cwd, {}) == module.parents[2] / ".env"


@pytest.mark.parametrize("absolute", [False, True])
def test_proposal_worktree_and_main_share_one_env(tmp_path, absolute):
    main, module, _ = worktree(tmp_path, absolute)
    cwd = tmp_path / "unrelated"
    assert probe.proposed_env(module, cwd, {}) == main / ".env"
    assert probe.proposed_env(main / "src/contextvoice/config.py", cwd, {}) == main / ".env"


@pytest.mark.parametrize(
    "fault", ["bad-pointer", "missing-common", "large", "decode", "nonstandard", "no-main-project"]
)
def test_proposal_bad_metadata_falls_back_without_scanning(tmp_path, fault):
    main, module, admin = worktree(tmp_path)
    if fault == "bad-pointer":
        (module.parents[2] / ".git").write_text("unexpected\n")
    elif fault == "missing-common":
        (admin / "commondir").unlink()
    elif fault == "large":
        (admin / "commondir").write_text("x" * 4097)
    elif fault == "decode":
        (admin / "commondir").write_bytes(b"\xff")
    elif fault == "nonstandard":
        (admin / "commondir").write_text(str(tmp_path / "external.git"))
    else:
        (main / "pyproject.toml").unlink()
    assert probe.proposed_env(module, tmp_path, {}) == module.parents[2] / ".env"


def test_proposal_installed_wheel_uses_only_cwd(tmp_path):
    module = tmp_path / "venv/Lib/site-packages/contextvoice/config.py"
    # Even an unrelated enclosing project must not supply the wheel's default.
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    assert probe.proposed_env(module, tmp_path / "launch", {}) == tmp_path / "launch/.env"


@pytest.mark.parametrize("value", ["absent.env", ""])
def test_proposal_explicit_route_never_inspects_metadata(monkeypatch, tmp_path, value):
    def forbidden(*args, **kwargs):
        raise AssertionError("explicit env must skip all root discovery")

    monkeypatch.setattr(probe, "default_repo_main", forbidden)
    assert (
        probe.proposed_env(tmp_path / "config.py", tmp_path, {"CONTEXTVOICE_ENV": value}) == value
    )


def test_proposal_never_opens_env_or_starts_process(monkeypatch, tmp_path):
    main, module, _ = worktree(tmp_path)
    original = Path.open
    opened = []

    def guarded(path, *args, **kwargs):
        assert path.name in {".git", "commondir"}
        opened.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert probe.proposed_env(module, tmp_path, {}) == main / ".env"
    assert opened == [".git", "commondir"]
    assert "subprocess" not in probe.__dict__
