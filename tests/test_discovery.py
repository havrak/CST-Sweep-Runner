"""
Tests for CST installation discovery.

Discovery is testable without CST installed, because it only inspects directory
names and paths. The cases below cover the failure that prompted the module: the
library's own lookup checks only 'Program Files (x86)', while recent releases
install to 'Program Files'.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sweeprunner import discovery


def _make_install(root: Path, year: int, *, python_lib: bool = True,
                  design_env: bool = True) -> Path:
    """Create a fake CST installation tree under `root`."""
    install = root / f"CST Studio Suite {year}"
    install.mkdir(parents=True)

    if python_lib:
        (install / "AMD64" / "python_cst_libraries").mkdir(parents=True)
    if design_env:
        (install / "CST DESIGN ENVIRONMENT.exe").write_text("")

    return install


class TestScan:
    def test_finds_install_in_program_files(self, tmp_path: Path, monkeypatch):
        """The case that failed: CST under 'Program Files', not '(x86)'."""
        _make_install(tmp_path, 2026)
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)
        monkeypatch.setenv(discovery.ENV_VAR, "")

        installs = discovery.scan_installations()
        assert len(installs) == 1
        assert installs[0].version == 2026

    def test_finds_install_in_program_files_x86(self, tmp_path: Path,
                                                monkeypatch):
        _make_install(tmp_path, 2024)
        monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
        monkeypatch.delenv("PROGRAMFILES", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)

        installs = discovery.scan_installations()
        assert [i.version for i in installs] == [2024]

    def test_newest_first(self, tmp_path: Path, monkeypatch):
        _make_install(tmp_path, 2023)
        _make_install(tmp_path, 2026)
        _make_install(tmp_path, 2024)
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)

        installs = discovery.scan_installations()
        assert [i.version for i in installs] == [2026, 2024, 2023]

    def test_skips_directory_without_python_lib(self, tmp_path: Path,
                                                monkeypatch):
        """
        A leftover directory from an uninstall must not be accepted: without the
        Python library folder, importing `cst` would fail later with a message
        that does not mention the real cause.
        """
        _make_install(tmp_path, 2026, python_lib=False)
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)

        assert discovery.scan_installations() == []

    def test_ignores_unrelated_directories(self, tmp_path: Path,
                                           monkeypatch):
        (tmp_path / "Some Other Software").mkdir()
        (tmp_path / "CST Studio Suite").mkdir()
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)

        assert discovery.scan_installations() == []

    def test_design_env_flag(self, tmp_path: Path, monkeypatch):
        _make_install(tmp_path, 2026, design_env=False)
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)

        installs = discovery.scan_installations()
        assert len(installs) == 1
        assert not installs[0].has_design_env


class TestResolve:
    def test_explicit_path_wins(self, tmp_path: Path, monkeypatch):
        explicit = _make_install(tmp_path / "custom", 2026)
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path / "empty"))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)

        install = discovery.resolve_install(explicit)
        assert install.path == explicit

    def test_env_var_used(self, tmp_path: Path, monkeypatch):
        install = _make_install(tmp_path, 2026)
        monkeypatch.setenv(discovery.ENV_VAR, str(install))
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path / "empty"))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)

        assert discovery.resolve_install().path == install

    def test_explicit_path_validated(self, tmp_path: Path):
        """
        An explicit path is checked, not trusted: a directory without the Python
        library folder would otherwise fail later with a confusing ImportError.
        """
        bogus = tmp_path / "not_cst"
        bogus.mkdir()

        with pytest.raises(RuntimeError, match="does not look like"):
            discovery.resolve_install(bogus)

    def test_error_lists_searched_paths(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)
        monkeypatch.delenv(discovery.ENV_VAR, raising=False)

        with pytest.raises(RuntimeError) as excinfo:
            discovery.resolve_install()

        message = str(excinfo.value)
        assert str(tmp_path) in message
        assert discovery.ENV_VAR in message
        assert "--cst-install" in message


class TestDescribe:
    def test_includes_version_and_path(self, tmp_path: Path):
        install = discovery.CstInstall(
            version=2026, path=tmp_path, has_design_env=True)
        text = discovery.describe(install)
        assert "2026" in text
        assert str(tmp_path) in text

    def test_notes_missing_design_env(self, tmp_path: Path):
        install = discovery.CstInstall(
            version=2026, path=tmp_path, has_design_env=False)
        assert "design environment not found" in discovery.describe(install)
