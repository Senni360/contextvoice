"""Data-root resolution is portable and never depends on the developer's D: drive."""

from __future__ import annotations

from pathlib import Path

from contextvoice.config_paths import default_data_root


def test_explicit_env_wins(tmp_path):
    env = {"CONTEXTVOICE_DATA": str(tmp_path / "x")}
    assert default_data_root(env, platform="win32", legacy=tmp_path) == tmp_path / "x"


def test_existing_legacy_root_is_kept_on_windows(tmp_path):
    assert default_data_root({}, platform="win32", legacy=tmp_path) == tmp_path


def test_windows_falls_back_to_localappdata(tmp_path):
    env = {"LOCALAPPDATA": str(tmp_path / "local")}
    root = default_data_root(env, platform="win32", legacy=tmp_path / "missing")
    assert root == tmp_path / "local" / "contextvoice"


def test_windows_without_localappdata_uses_home(tmp_path):
    root = default_data_root({}, platform="win32", home=tmp_path, legacy=tmp_path / "missing")
    assert root == tmp_path / "AppData" / "Local" / "contextvoice"


def test_legacy_root_ignored_off_windows(tmp_path):
    root = default_data_root({}, platform="linux", home=tmp_path, legacy=tmp_path)
    assert root == tmp_path / ".local" / "share" / "contextvoice"


def test_linux_honours_xdg_data_home(tmp_path):
    env = {"XDG_DATA_HOME": str(tmp_path / "xdg")}
    assert default_data_root(env, platform="linux", home=Path("/nowhere")) == (
        tmp_path / "xdg" / "contextvoice"
    )


def test_macos_application_support(tmp_path):
    root = default_data_root({}, platform="darwin", home=tmp_path)
    assert root == tmp_path / "Library" / "Application Support" / "contextvoice"


def test_blank_env_values_are_ignored(tmp_path):
    env = {"CONTEXTVOICE_DATA": "  ", "XDG_DATA_HOME": ""}
    root = default_data_root(env, platform="linux", home=tmp_path)
    assert root == tmp_path / ".local" / "share" / "contextvoice"
