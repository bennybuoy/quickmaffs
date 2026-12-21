"""Unified native shared-library discovery and loading for QuickMAFFS.

Search order for ``find_native_library(lib_name)``:
1. Optional explicit per-library environment variable (e.g. ``QUICKMAFFS_CORE_SO``).
2. ``QUICKMAFFS_NATIVE_DIR`` environment variable (directory containing compiled libs).
3. ``quickmaffs/_native/`` (wheel-bundled prebuilt shared libraries).
4. ``<repo>/native/`` (in-tree development checkout).

Zero SciPy dependency; pure Python standard library.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys

__all__ = [
    "find_native_library",
    "list_available_native_libraries",
    "load_native_library",
    "native_search_dirs",
]

_KNOWN_EXTENSIONS: tuple[str, ...] = (".so", ".dylib", ".dll")


def _platform_extensions() -> tuple[str, ...]:
    """Return shared-library extensions prioritized for the current platform."""
    if sys.platform == "darwin":
        return (".dylib", ".so", ".dll")
    if sys.platform == "win32":
        return (".dll", ".so", ".dylib")
    return (".so", ".dylib", ".dll")


def _candidate_filenames(lib_name: str) -> tuple[str, ...]:
    """Expand a logical library name or filename into ordered platform candidates."""
    raw = str(lib_name).strip()
    if not raw:
        raise ValueError("lib_name must be a non-empty string.")
    if any(sep in raw for sep in ("/", "\\")):
        raise ValueError(f"lib_name must be a library name, not a path: {lib_name!r}.")

    candidates: list[str] = []
    lower = raw.lower()
    stem = raw
    for ext in _KNOWN_EXTENSIONS:
        if lower.endswith(ext):
            candidates.append(raw)
            stem = raw[: -len(ext)]
            break

    base = stem[3:] if stem.startswith("lib") and len(stem) > 3 else stem
    for ext in _platform_extensions():
        if ext == ".dll":
            names = (f"{base}.dll", f"lib{base}.dll")
        else:
            names = (f"lib{base}{ext}", f"{base}{ext}")
        for name in names:
            if name not in candidates:
                candidates.append(name)
    return tuple(candidates)


def native_search_dirs() -> list[Path]:
    """Return ordered native shared-library search directories.

    Order:
      1. ``QUICKMAFFS_NATIVE_DIR`` (if set and non-empty; supports ``os.pathsep``-separated entries)
      2. ``quickmaffs/_native`` (wheel-bundled binaries)
      3. ``<repo>/native`` (development checkout)
    """
    dirs: list[Path] = []
    env_dir = os.environ.get("QUICKMAFFS_NATIVE_DIR", "").strip()
    if env_dir:
        for part in env_dir.split(os.pathsep):
            part_s = part.strip()
            if part_s:
                p = Path(part_s).expanduser()
                if p not in dirs:
                    dirs.append(p)

    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_native"
    if bundled not in dirs:
        dirs.append(bundled)

    dev_native = pkg_dir.parent / "native"
    if dev_native not in dirs:
        dirs.append(dev_native)

    return dirs


def _try_load_library(path: Path, required_symbol: str | None = None) -> ctypes.CDLL | None:
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        return None
    if required_symbol is not None and not hasattr(lib, required_symbol):
        return None
    return lib


def _iter_candidate_paths(lib_name: str, *, env_var: str | None = None) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    if env_var:
        override = os.environ.get(env_var, "").strip()
        if override:
            cand = Path(override).expanduser()
            if cand.is_file():
                resolved = cand.resolve()
                seen.add(resolved)
                out.append(resolved)

    filenames = _candidate_filenames(lib_name)
    for directory in native_search_dirs():
        if not directory.is_dir():
            continue
        for fname in filenames:
            cand = directory / fname
            if cand.is_file():
                resolved = cand.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    out.append(resolved)
    return out


def find_native_library(
    lib_name: str,
    *,
    env_var: str | None = None,
    required_symbol: str | None = None,
    verify_load: bool = False,
) -> Path | None:
    """Locate a compiled QuickMAFFS native shared library.

    Parameters
    ----------
    lib_name:
        Library stem or filename, e.g. ``"quickmaffs_core"``, ``"libquickmaffs_core"``,
        or ``"libquickmaffs_core.so"``.
    env_var:
        Optional environment variable holding a direct path override (e.g.
        ``"QUICKMAFFS_CORE_SO"``). Checked before ``QUICKMAFFS_NATIVE_DIR``.
    required_symbol:
        Optional C-ABI symbol name that must exist in the loaded shared library.
    verify_load:
        When ``True`` (or when ``required_symbol`` is set), verify each candidate
        can be loaded via ``ctypes.CDLL`` and skip unloadable files.

    Returns
    -------
    Path | None
        Resolved path to the first matching shared library, or ``None`` if not found.
    """
    must_load = bool(verify_load) or required_symbol is not None
    for resolved in _iter_candidate_paths(lib_name, env_var=env_var):
        if not must_load:
            return resolved
        if _try_load_library(resolved, required_symbol=required_symbol) is not None:
            return resolved
    return None


def load_native_library(
    lib_name: str,
    *,
    env_var: str | None = None,
    required_symbol: str | None = None,
) -> ctypes.CDLL | None:
    """Find and load the first working QuickMAFFS shared library via ``ctypes.CDLL``.

    Unloadable overrides (e.g. wrong architecture or corrupt stub) are skipped
    so later search directories remain reachable.
    """
    for resolved in _iter_candidate_paths(lib_name, env_var=env_var):
        lib = _try_load_library(resolved, required_symbol=required_symbol)
        if lib is not None:
            return lib
    return None


def list_available_native_libraries() -> dict[str, Path]:
    """Discover all compiled ``libquickmaffs_*`` libraries visible across search dirs."""
    found: dict[str, Path] = {}
    exts = set(_platform_extensions())
    for directory in native_search_dirs():
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if not entry.is_file() or entry.suffix.lower() not in exts:
                continue
            stem = entry.stem
            logical = stem[3:] if stem.startswith("lib") else stem
            if logical.startswith("quickmaffs_") and logical not in found:
                found[logical] = entry.resolve()
    return found
