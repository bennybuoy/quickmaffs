"""PEP 517 setuptools build hook compiling QuickMAFFS C99/C++20 native shared libraries.

Compiles all 16 C99 and C++20 native targets (7 C++20 + 9 C99) directly into
``<build_lib>/quickmaffs/_native/`` inside the wheel staging directory without
ever modifying the source tree.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - fallback for older setuptools + wheel
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel  # type: ignore[no-redef]
    except ImportError:
        _bdist_wheel = None  # type: ignore[assignment]


class BinaryDistribution(Distribution):
    """Mark distribution as platform-specific so wheels receive platform tags."""

    def has_ext_modules(self) -> bool:
        return True


def _shared_lib_filename(stem: str) -> str:
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    if sys.platform == "win32":
        return f"{stem}.dll"
    return f"lib{stem}.so"


def _discover_cpp_targets(native_dir: Path) -> list[tuple[Path, str]]:
    """Discover all QuickMAFFS C99 and C++20 translation units deterministically."""
    if not native_dir.is_dir():
        return []
    targets: list[tuple[Path, str]] = []
    for src in sorted([*native_dir.glob("quickmaffs_*.cpp"), *native_dir.glob("quickmaffs_*.c")]):
        targets.append((src, _shared_lib_filename(src.stem)))
    return targets


def _detect_darwin_libomp_prefix() -> Path | None:
    """Detect Homebrew/MacPorts libomp prefix on macOS unless disabled via QUICKMAFFS_NO_OPENMP=1."""
    if os.environ.get("QUICKMAFFS_NO_OPENMP", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_prefix = os.environ.get("QUICKMAFFS_LIBOMP_PREFIX", "").strip()
    candidates: list[Path] = []
    if env_prefix:
        candidates.append(Path(env_prefix))
    candidates.extend(
        [
            Path("/opt/homebrew/opt/libomp"),
            Path("/usr/local/opt/libomp"),
            Path("/opt/local"),
        ]
    )
    for cand in candidates:
        if (cand / "include" / "omp.h").is_file() and (
            (cand / "lib" / "libomp.dylib").is_file() or (cand / "lib" / "libomp.a").is_file()
        ):
            return cand
    return None


def _build_compile_command(src: Path, out_path: Path, native_dir: Path, install_name: str | None = None) -> list[str]:
    """Construct portable C99 or C++20 shared-library compiler invocation."""
    machine = platform.machine().lower()
    is_x86_64 = machine in ("x86_64", "amd64")
    native_opt = os.environ.get("QUICKMAFFS_NATIVE_OPT", "0").strip() == "1"
    is_c = src.suffix == ".c"
    standard = "-std=c99" if is_c else "-std=c++20"
    split_posix = sys.platform != "win32"
    extra_flags = shlex.split(os.environ.get("CFLAGS" if is_c else "CXXFLAGS", ""), posix=split_posix)
    default = ("clang" if sys.platform == "darwin" else "gcc") if is_c else (
        "clang++" if sys.platform == "darwin" else "g++"
    )
    compiler = shlex.split(os.environ.get("CC" if is_c else "CXX", default), posix=split_posix) or [default]

    if sys.platform == "darwin":
        opt_flags = ["-O3", "-march=native"] if native_opt else (
            ["-O3", "-march=x86-64", "-mtune=generic"] if is_x86_64 else ["-O3"]
        )
        omp_flags: list[str] = []
        omp_prefix = _detect_darwin_libomp_prefix()
        if omp_prefix is not None:
            omp_flags = [
                "-Xpreprocessor",
                "-fopenmp",
                f"-I{omp_prefix / 'include'}",
                f"-L{omp_prefix / 'lib'}",
                "-lomp",
                f"-Wl,-rpath,{omp_prefix / 'lib'}",
            ]
        install_name_flags = [f"-Wl,-install_name,@loader_path/{install_name or out_path.name}"]
        cmd = [
            *compiler,
            *opt_flags,
            standard,
            "-fPIC",
            "-dynamiclib",
            *install_name_flags,
            f"-I{native_dir}",
            *omp_flags,
            *extra_flags,
            str(src),
            "-o",
            str(out_path),
        ]
        return cmd

    no_openmp = os.environ.get("QUICKMAFFS_NO_OPENMP", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if sys.platform == "win32":
        opt_flags = ["-O3", "-march=native"] if native_opt else (
            ["-O3", "-march=x86-64", "-mtune=generic"] if is_x86_64 else ["-O3"]
        )
        omp_flags = [] if no_openmp else ["-fopenmp"]
        return [
            *compiler,
            *opt_flags,
            standard,
            "-shared",
            "-Wl,--export-all-symbols",
            *omp_flags,
            f"-I{native_dir}",
            *extra_flags,
            str(src),
            "-lm",
            "-o",
            str(out_path),
        ]

    # Linux / POSIX default: portable x86-64 baseline with runtime FMV (AVX-512/AVX2/Scalar)
    if native_opt:
        opt_flags = ["-O3", "-march=native"]
    elif is_x86_64:
        opt_flags = ["-O3", "-march=x86-64", "-mtune=generic"]
    else:
        opt_flags = ["-O3"]

    omp_flags = [] if no_openmp else ["-fopenmp"]
    return [
        *compiler,
        *opt_flags,
        standard,
        "-fPIC",
        "-shared",
        *omp_flags,
        f"-I{native_dir}",
        *extra_flags,
        str(src),
        "-lm",
        "-o",
        str(out_path),
    ]


def _compile_one_target(src: Path, out_dir: Path, lib_filename: str, native_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / lib_filename
    tmp_path = out_dir / f".{lib_filename}.tmp.{os.getpid()}"
    cmd = _build_compile_command(src, tmp_path, native_dir, install_name=lib_filename)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile {src.name} -> {lib_filename} (exit {proc.returncode}).\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stdout:\n{proc.stdout}\n"
                f"Stderr:\n{proc.stderr}"
            )
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return final_path


class BuildNativePy(_build_py):
    """Custom ``build_py`` compiling C++20 native libraries into wheel ``build_lib``."""

    def _native_dir(self) -> Path:
        return Path(__file__).resolve().parent / "native"

    def _native_output_dir(self) -> Path:
        return Path(self.build_lib) / "quickmaffs" / "_native"

    def _skip_native(self) -> bool:
        return os.environ.get("QUICKMAFFS_SKIP_NATIVE_BUILD", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )

    def _compile_native_libraries(self) -> list[Path]:
        if self._skip_native():
            return []
        native_dir = self._native_dir()
        targets = _discover_cpp_targets(native_dir)
        if not targets:
            raise RuntimeError(
                f"No native C/C++ sources found in {native_dir}; "
                "ensure native/ C++ sources are present in the source distribution "
                "or set QUICKMAFFS_SKIP_NATIVE_BUILD=1."
            )
        out_dir = self._native_output_dir()
        # Safety invariant: never write compiled libraries into the source package tree
        src_pkg_native = (Path(__file__).resolve().parent / "quickmaffs" / "_native").resolve()
        if getattr(self, "editable_mode", False) or out_dir.resolve() == src_pkg_native:
            return []
        out_dir.mkdir(parents=True, exist_ok=True)

        max_workers_env = os.environ.get("QUICKMAFFS_BUILD_JOBS", "").strip()
        if max_workers_env.isdigit() and int(max_workers_env) > 0:
            max_workers = min(len(targets), int(max_workers_env))
        else:
            max_workers = min(len(targets), max(1, os.cpu_count() or 1))

        built: list[Path] = []
        if max_workers <= 1:
            for src, lib_name in targets:
                built.append(_compile_one_target(src, out_dir, lib_name, native_dir))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(_compile_one_target, src, out_dir, lib_name, native_dir): lib_name
                    for src, lib_name in targets
                }
                for fut in as_completed(futs):
                    built.append(fut.result())
        return sorted(built)

    def run(self) -> None:
        super().run()
        self._built_native_libs = self._compile_native_libraries()

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        if not self._skip_native():
            out_dir = self._native_output_dir()
            src_pkg_native = (Path(__file__).resolve().parent / "quickmaffs" / "_native").resolve()
            if not getattr(self, "editable_mode", False) and out_dir.resolve() != src_pkg_native:
                for _, lib_name in _discover_cpp_targets(self._native_dir()):
                    cand = str(out_dir / lib_name)
                    if cand not in outputs:
                        outputs.append(cand)
        return outputs


cmdclass: dict[str, type] = {"build_py": BuildNativePy}

if _bdist_wheel is not None:
    class QuickMAFFSBdistWheel(_bdist_wheel):
        """Emit platform-tagged, Python-ABI-independent wheels for ctypes C-ABI libraries."""

        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            if sys.platform == "darwin" and plat.endswith("_universal2"):
                tokens = shlex.split(os.environ.get("CXXFLAGS", ""))
                archs = {
                    tokens[i + 1]
                    for i in range(len(tokens) - 1)
                    if tokens[i] == "-arch"
                }
                if not ({"arm64", "x86_64"} <= archs):
                    if archs == {"arm64"}:
                        arch = "arm64"
                    elif archs == {"x86_64"}:
                        arch = "x86_64"
                    else:
                        arch = platform.machine().lower()
                    if arch in ("arm64", "x86_64"):
                        plat = plat[: -len("_universal2")] + f"_{arch}"
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = QuickMAFFSBdistWheel


if __name__ == "__main__":
    setup(
        distclass=BinaryDistribution,
        cmdclass=cmdclass,
    )
