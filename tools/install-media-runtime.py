#!/usr/bin/env python3
"""Install Beholdd's pinned Wan GPU dependencies into an independent environment."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MEDIA = Path(__file__).resolve().parent.parent / "runtimes" / "media"
INSTALL_RESERVE_BYTES = 7 * 1024**3


def preflight_destination(directory: Path, *, resume: bool = False) -> None:
    filesystem = os.statvfs(directory)
    if filesystem.f_flag & os.ST_NOEXEC:
        raise ValueError(
            "The runtime destination is mounted noexec. Install the Python environment on an executable filesystem; model weights and generated media may remain on a noexec share."
        )
    required = 512 * 1024**2 if resume else INSTALL_RESERVE_BYTES
    available = filesystem.f_bavail * filesystem.f_frsize
    if available < required:
        raise ValueError(
            f"Insufficient runtime storage: {available / 1024**3:.1f} GiB free; at least {required / 1024**3:.1f} GiB required before copying."
        )


def canonical(name):
    return name.lower().replace("_", "-").replace(".", "-")


def make_environment(root: Path) -> tuple[Path, Path]:
    """A copied interpreter and standard pyvenv.cfg also work on shares without symlinks."""
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    site = root / "venv" / "lib" / f"python{version}" / "site-packages"
    site.mkdir(parents=True)
    executable = root / "venv" / "bin" / "python"
    executable.parent.mkdir()
    base = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    shutil.copyfile(base, executable)
    executable.chmod(0o755)
    (root / "venv" / "pyvenv.cfg").write_text(
        f"home = {base.parent}\ninclude-system-site-packages = false\nversion = {platform.python_version()}\nprompt = beholdd-media\n"
    )
    return executable, site


def adopt_packages(
    source: Path, target: Path, packages: dict, *, resume=False, workers=16
) -> int:
    sites = list(source.glob("lib/python3.12/site-packages"))
    if len(sites) != 1:
        raise ValueError("Adoption needs a Python 3.12 virtual environment.")
    site = sites[0].resolve()
    installed = {
        canonical(d.metadata["Name"]): d
        for d in importlib.metadata.distributions(path=[str(site)])
    }
    owned = {}
    for name, version in packages.items():
        dist = installed.get(canonical(name))
        if dist is None or dist.version != version:
            raise ValueError(f"The source environment must contain {name}=={version}.")
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        if direct.get("dir_info", {}).get("editable"):
            raise ValueError(
                f"Pinned third-party dependency {name} is editable; reinstall it from a wheel."
            )
        record = dist.read_text("RECORD")
        if not record:
            raise ValueError(f"Missing installed-file record for {name}.")
        for row in csv.reader(record.splitlines()):
            relative = Path(row[0])
            # Environment entry points are deliberately not adopted, nor are local import hooks.
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or relative.suffix == ".pth"
            ):
                continue
            if "__pycache__" in relative.parts or relative.suffix == ".pyc":
                continue
            original = site / relative
            if not original.exists():
                raise ValueError(f"Installed dependency file is missing: {relative}.")
            resolved = original.resolve()
            if not resolved.is_relative_to(site):
                raise ValueError(
                    f"Dependency file escapes its environment: {relative}."
                )
            if resolved.is_file():
                size = resolved.stat().st_size
                if len(row) > 2 and row[2] and int(row[2]) != size:
                    raise ValueError(
                        f"Installed dependency file has the wrong size: {relative}."
                    )
                expected = row[1] if len(row) > 1 and row[1] else ""
                owned[relative] = (size, expected)

    parents = {target}
    if target.exists() and (
        list(target.glob("*.pth"))
        or (target / "sitecustomize.py").exists()
        or (target / "usercustomize.py").exists()
    ):
        raise ValueError("Adoption staging contains an unexpected Python startup hook.")
    for relative in owned:
        parent = (target / relative).parent
        while parent != target:
            parents.add(parent)
            parent = parent.parent

    def make_directory(directory):
        if directory.is_symlink():
            raise ValueError(
                "A dependency staging tree must not contain symbolic links."
            )
        directory.mkdir(parents=True, exist_ok=True)

    def digest(path, algorithm):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, algorithm).digest()

    def transfer(relative):
        original = site / relative
        destination = target / relative
        size, recorded = owned[relative]
        if destination.is_symlink():
            raise ValueError(f"Staged dependency is a symbolic link: {relative}.")
        if recorded:
            algorithm, encoded = recorded.split("=", 1)
            expected = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        else:
            algorithm, expected = "sha256", digest(original, "sha256")
        if (
            resume
            and destination.is_file()
            and destination.stat().st_size == size
            and digest(destination, algorithm) == expected
        ):
            return False
        # Each new payload is one ordinary copy, without timestamp/xattr round trips. Open
        # with its required execution bits (notably the bundled FFmpeg binary) immediately.
        mode = 0o600 | (original.stat().st_mode & 0o111)
        temporary = destination.with_name(destination.name + ".beholdd-copy-part")
        checksum = hashlib.new(algorithm)
        try:
            descriptor = os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode
            )
            with os.fdopen(descriptor, "wb") as output, original.open("rb") as incoming:
                while block := incoming.read(1024 * 1024):
                    output.write(block)
                    checksum.update(block)
            if temporary.stat().st_size != size or checksum.digest() != expected:
                raise ValueError(f"Dependency hash verification failed: {relative}.")
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return True

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(
            executor.map(
                make_directory, sorted(parents, key=lambda path: len(path.parts))
            )
        )
        copied = 0
        for completed, changed in enumerate(
            executor.map(transfer, sorted(owned)), start=1
        ):
            copied += changed
            if completed % 2000 == 0:
                print(
                    f"Verified {completed}/{len(owned)} files; copied {copied}.",
                    flush=True,
                )
    return len(owned)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", required=True, type=Path)
    parser.add_argument("--profile", choices=["rocm-gfx1151"], default="rocm-gfx1151")
    parser.add_argument(
        "--adopt-env",
        type=Path,
        help="Copy only pinned third-party dependencies from an existing Python environment; no network.",
    )
    parser.add_argument(
        "--resume-staging",
        type=Path,
        help="Resume a previously interrupted owned dependency adoption; verified files are preserved.",
    )
    parser.add_argument(
        "--workers", type=int, default=16, help="Concurrent dependency copies (1–32)."
    )
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 32:
        parser.error("workers must be between 1 and 32")
    if args.resume_staging and not args.adopt_env:
        parser.error("--resume-staging requires --adopt-env")
    if (
        sys.version_info[:2] != (3, 12)
        or platform.system() != "Linux"
        or platform.machine() != "x86_64"
    ):
        parser.error(
            "The current media runtime profile requires Linux x86_64 and Python 3.12."
        )
    destination = args.runtime_dir.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        parser.error(
            "Runtime directory already exists. Choose a new directory; existing environments are never overwritten."
        )
    manifest = json.loads((MEDIA / "wan-manifest.json").read_text())
    packages = manifest["runtime"]["packages"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    preflight_destination(destination.parent, resume=bool(args.resume_staging))
    if args.resume_staging:
        staging = args.resume_staging.expanduser().absolute()
        if staging.is_symlink() or not staging.is_dir() or staging == destination:
            parser.error(
                "Resume staging must be an existing separate directory, without symlinks."
            )
        if {entry.name for entry in staging.iterdir()} - {
            "venv",
            "lib",
            "runtime.json",
        }:
            parser.error("Staging contains files outside the media environment layout.")
        python = staging / "venv" / "bin" / "python"
        site = staging / "venv" / "lib" / "python3.12" / "site-packages"
        if not python.is_file() or not site.is_dir():
            parser.error("Staging does not contain the copied media environment.")
        preflight_destination(staging, resume=True)
        if staging.stat().st_dev != destination.parent.stat().st_dev:
            parser.error(
                "Resume staging and runtime target must be on the same filesystem. Adopt the staged environment into a new executable destination instead."
            )
    else:
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}-install-", dir=destination.parent
            )
        )
        python, site = make_environment(staging)
    try:
        if args.adopt_env:
            print(
                f"Copying pinned third-party dependencies into {destination}…",
                flush=True,
            )
            count = adopt_packages(
                args.adopt_env.expanduser().resolve(),
                site,
                packages,
                resume=bool(args.resume_staging),
                workers=args.workers,
            )
            mode = "adopted-third-party-packages"
            print(
                f"Copied {count} dependency files; no project code or editable hooks.",
                flush=True,
            )
        else:
            subprocess.run([str(python), "-I", "-m", "ensurepip"], check=True)
            requirements = MEDIA / f"requirements-{args.profile}.txt"
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-m",
                    "pip",
                    "install",
                    "--require-hashes",
                    "--no-deps",
                    "-r",
                    str(requirements),
                ],
                check=True,
            )
            mode = "installed-from-pinned-requirements"
        native = staging / "lib"
        native.mkdir(exist_ok=True)
        numa = Path("/lib/x86_64-linux-gnu/libnuma.so.1")
        if numa.is_file():
            # The ROCm wheel requests the development loader name, absent on some Linux hosts.
            shutil.copyfile(numa, native / "libnuma.so")
        (staging / "runtime.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "profile": args.profile,
                    "python": platform.python_version(),
                    "installation": mode,
                    "packages": packages,
                    "manifestSha256": hashlib.sha256(
                        (MEDIA / "wan-manifest.json").read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
        # An isolated import check validates the copied prefix without touching weights or GPU.
        environment = {
            k: v
            for k, v in os.environ.items()
            if k
            not in {
                "PYTHONPATH",
                "PYTHONHOME",
                "VIRTUAL_ENV",
                "LD_PRELOAD",
                "LD_LIBRARY_PATH",
            }
        }
        environment["LD_LIBRARY_PATH"] = str(native)
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                "import torch,diffusers,transformers,imageio_ffmpeg; print('Media dependencies:',torch.__version__,diffusers.__version__,transformers.__version__)",
            ],
            env=environment,
            check=True,
        )
        if destination.exists() or destination.is_symlink():
            raise ValueError(
                "Runtime target appeared during installation; it was not overwritten."
            )
        staging.rename(destination)
        print(
            f"Media runtime installed: {destination}\nWeights were not downloaded or modified.",
            flush=True,
        )
    except BaseException:
        if args.adopt_env:
            print(
                f"Installation stopped. Verified staging is preserved at: {staging}",
                file=sys.stderr,
                flush=True,
            )
        else:
            shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    run()
