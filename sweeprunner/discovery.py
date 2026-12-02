"""
CST installation discovery.

`py4cst.installation_util` searches only `C:\\Program Files (x86)`. Recent CST
releases install to `C:\\Program Files`, so that lookup finds nothing and raises
"no installation directory found at standard paths" on a machine where CST is
plainly installed.

This module searches both parents, validates that each candidate actually looks
like a CST installation, and returns the candidates so the caller can choose.
The install directory is then passed to `Interface(version_or_install_dir=...)`
explicitly, which bypasses the library's own lookup entirely.

Resolution order, first hit wins:

    1. an explicit path given by the caller
    2. the CST_INSTALL_DIR environment variable
    3. the newest valid installation found by scanning both Program Files
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# CST writes its version into the directory name as a four-digit year.
_DIR_NAME_RE = re.compile(r"^CST Studio Suite (\d{4})$", re.IGNORECASE)

# Relative to the install directory. This is what has to be on sys.path for the
# `cst` package to be importable, so its presence is the real validity test.
_PY_LIB_SUBDIR = Path("AMD64") / "python_cst_libraries"

# The design environment executable. Used only as a secondary signal, since a
# server-only install may lack it.
_DESIGN_ENV_EXE = "CST DESIGN ENVIRONMENT.exe"

ENV_VAR = "CST_INSTALL_DIR"


@dataclass(frozen=True)
class CstInstall:
    """One discovered CST installation."""

    version: int
    path: Path
    has_design_env: bool

    @property
    def python_lib_path(self) -> Path:
        return self.path / _PY_LIB_SUBDIR

    def __str__(self) -> str:
        return f"CST Studio Suite {self.version} at {self.path}"


# --------------------------------------------------------------------------- #
# Searching
# --------------------------------------------------------------------------- #

def program_files_parents() -> list[Path]:
    """
    Directories that may contain a CST installation.

    Both the 64-bit and 32-bit trees are searched, because CST's install
    location has moved between releases and neither can be assumed.
    """
    parents: list[Path] = []

    for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432"):
        raw = os.environ.get(env)
        if raw:
            candidate = Path(raw)
            if candidate.is_dir() and candidate not in parents:
                parents.append(candidate)

    # Fall back to the conventional names, in case the environment variables
    # are absent (a service account, or a shell that stripped them).
    for name in ("Program Files", "Program Files (x86)"):
        candidate = Path("C:/") / name
        if candidate.is_dir() and candidate not in parents:
            parents.append(candidate)

    return parents


def scan_installations() -> list[CstInstall]:
    """
    Every valid CST installation found, newest first.

    A directory counts as an installation only when the Python library folder
    exists, since that is what has to be importable. A bare `CST Studio Suite
    2026` directory left behind by an uninstall would otherwise be accepted.
    """
    found: dict[int, CstInstall] = {}

    for parent in program_files_parents():
        try:
            entries = list(parent.iterdir())
        except (PermissionError, OSError):
            continue

        for entry in entries:
            if not entry.is_dir():
                continue

            match = _DIR_NAME_RE.match(entry.name)
            if not match:
                continue

            version = int(match.group(1))
            if not (entry / _PY_LIB_SUBDIR).is_dir():
                continue

            # Keep the newest when two parents hold the same version.
            if version not in found:
                found[version] = CstInstall(
                    version=version,
                    path=entry,
                    has_design_env=(entry / _DESIGN_ENV_EXE).is_file(),
                )

    return sorted(found.values(), key=lambda install: install.version,
                  reverse=True)


def find_installations() -> list[CstInstall]:
    """
    All candidate installations, including one named explicitly.

    An explicit path is validated rather than trusted: passing a directory that
    has no Python library folder would produce a confusing ImportError later.
    """
    candidates: list[CstInstall] = []

    explicit = os.environ.get(ENV_VAR)
    if explicit:
        install = _validate(Path(explicit))
        if install is not None:
            candidates.append(install)

    for install in scan_installations():
        if install.path not in {c.path for c in candidates}:
            candidates.append(install)

    return candidates


def _validate(path: Path) -> CstInstall | None:
    """Turn an explicit path into a CstInstall, or None if it is not valid."""
    if not path.is_dir():
        return None
    if not (path / _PY_LIB_SUBDIR).is_dir():
        return None

    match = _DIR_NAME_RE.match(path.name)
    version = int(match.group(1)) if match else 0

    return CstInstall(
        version=version,
        path=path,
        has_design_env=(path / _DESIGN_ENV_EXE).is_file(),
    )


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #

def resolve_install(explicit: str | Path | None = None) -> CstInstall:
    """
    Pick the installation to use, or raise with an actionable message.

    An explicit path is honoured even if its directory name does not carry a
    version, which matters for a non-standard layout.
    """
    if explicit is not None:
        install = _validate(Path(explicit))
        if install is None:
            raise RuntimeError(
                f"{explicit} does not look like a CST installation: the "
                f"directory '{_PY_LIB_SUBDIR}' is missing.\n"
                f"Point --cst-install at the folder that contains "
                f"'{_PY_LIB_SUBDIR}', typically\n"
                f"    C:\\Program Files\\CST Studio Suite <year>"
            )
        return install

    candidates = find_installations()
    if not candidates:
        searched = "\n".join(f"    {p}" for p in program_files_parents())
        raise RuntimeError(
            "No CST installation found.\n"
            f"Searched for 'CST Studio Suite <year>' containing "
            f"'{_PY_LIB_SUBDIR}' under:\n{searched}\n"
            f"Set the {ENV_VAR} environment variable, or pass "
            f"--cst-install, to the install directory, e.g.\n"
            f"    C:\\Program Files\\CST Studio Suite 2026"
        )

    return candidates[0]


def describe(install: CstInstall) -> str:
    """One-line summary, for logging at startup."""
    note = "" if install.has_design_env else "  (design environment not found)"
    return f"{install}{note}"


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #

def main() -> int:
    """Print what discovery finds, for a quick manual check."""
    print(f"platform     : {sys.platform}")
    print(f"env {ENV_VAR} : {os.environ.get(ENV_VAR) or '(unset)'}")
    print("searching    :")
    for parent in program_files_parents():
        print(f"    {parent}")

    candidates = find_installations()
    if not candidates:
        print("\nno installations found")
        return 1

    print(f"\n{len(candidates)} candidate(s), newest first:")
    for install in candidates:
        print(f"    {describe(install)}")
        print(f"      python lib: {install.python_lib_path}")

    print(f"\nwould use: {describe(candidates[0])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
