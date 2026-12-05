#!/usr/bin/env python3
"""Build the portable folder — an embedded CPython, the app payload and a launcher.

Driven by the task runner, never run directly:

    python tasks.py portable [--out DIR] [--run NAME] [--force]

**Why an embedded interpreter rather than a frozen .exe.** Nothing is frozen, so
`Path(__file__).resolve().parents[1]` — the way nine modules in `src/` find `config/`,
`runs/`, `data/` and `drafts/` — still resolves to a real directory on disk. The payload
keeps the repository's own layout, so not one line of the app changes and the portable
build runs the same code the test suite runs. A PyInstaller build would need every one of
those call sites taught about `sys._MEIPASS`, and an unsigned 700 MB executable that opens
a local server is also exactly what SmartScreen blocks on a school laptop.

**The folder is a build artefact.** It must never be committed (CLAUDE.md rule 4), which
is why `--out` refuses any destination inside the repository.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# The embedded interpreter must be the same version the wheels were resolved for: pip
# installs for the interpreter running it, and this build hands that output to a different
# interpreter. Same minor version, same platform tag, or the C extensions will not load.
PYTHON_VERSION = "3.11.9"
EMBED_ZIP = f"python-{PYTHON_VERSION}-embed-amd64.zip"
EMBED_URL = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/{EMBED_ZIP}"
PTH_NAME = "python311._pth"

# A `._pth` file replaces sys.path wholesale and, as shipped, leaves `site` disabled —
# which means no `site-packages`, so pip's `--target` output would be invisible. These
# four lines are the whole difference between the embeddable zip and a usable interpreter.
PTH_BODY = "python311.zip\n.\nLib\\site-packages\n\nimport site\n"

# Removed after the install. Both are only needed to *compile* against libtorch; nothing
# imports them at runtime, and together they are a large share of the folder.
PRUNE_DIRS = ("torch/include", "torch/test")
PRUNE_SUFFIXES = (".lib",)

# macOS resource forks: they travel in shared folders, they are not files the app serves.
JUNK_PREFIXES = ("._",)

# The Visual C++ runtime the wheels are compiled against. The embeddable package ships
# `vcruntime140.dll` but not the C++ standard library, and torch and cv2 both link it.
# Every development machine has it — installed by Visual Studio, by Office, by half the
# games on the disk — so a build tested only where it was made would work here and fail on
# a freshly imaged school laptop with `ImportError: DLL load failed`. "Any computer" is not
# allowed to assume the redistributable, so the runtime travels beside python.exe, which is
# the app-local deployment Microsoft documents for exactly this.
VC_RUNTIME = (
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "concrt140.dll",
)

LAUNCHER_NAME = "Wittenberg.bat"
MANIFEST_NAME = "build-manifest.json"

# Written the moment the destination is claimed, so a build that dies half way leaves a
# folder the next `--force` can recognise as its own. Without it, a crash between the
# first mkdir and the manifest would produce a directory that `resolve_destination`
# correctly refuses to delete and that a human then has to clear by hand.
STAMP_NAME = ".wittenberg-portable"

# ASCII only, deliberately: cmd.exe reads a .bat in the console's OEM code page, and a
# stray em dash there is a mojibake line in the one file a teammate double-clicks.
LAUNCHER = """\
@echo off
rem Wittenberg - portable launcher.
rem
rem Starts the local app with the interpreter that travels in this folder. Nothing is
rem installed, nothing is written outside this folder, and nothing goes to the network.
rem Any argument given here is forwarded to the task runner, so `Wittenberg.bat --no-open`
rem starts the server without opening a browser.
setlocal
cd /d "%~dp0app"
"%~dp0python\\python.exe" tasks.py app %*
if errorlevel 1 (
  echo.
  echo Wittenberg could not start. The message above says why.
  pause
)
endlocal
"""

README = """\
Wittenberg — portable build
===========================

A Chladni plate analyser that runs entirely on this computer. Predicts the excitation
frequency of a plate from a photo of its nodal pattern.

HOW TO RUN
----------
Double-click {launcher}. A browser opens at http://127.0.0.1:8000.
To stop it, close the black console window.

The first launch takes a few seconds longer than the rest.

WHAT IT NEEDS
-------------
Windows 10 or 11, 64-bit. Nothing else.

No Python installation, no administrator rights, no internet connection. The interpreter
and every library live in the `python` folder next to this file.

The app binds 127.0.0.1 only — it is reachable from this computer and from nowhere else,
and it never makes an outbound request.

MOVING IT
---------
Copy the whole folder anywhere: another disk, a USB stick, another computer. Nothing is
registered with Windows and nothing outside the folder is touched. Do not copy `app` or
`python` on their own — they only work side by side.

Keep it on a writable disk. Photos you add through the /dades pages are written to
`app\\data` and `app\\drafts`, inside this folder.

WHAT IS INSIDE
--------------
  {launcher}   the launcher
  app\\             the application, its pages, its configuration and its trained model
  python\\          the interpreter and the libraries
  {manifest}   exactly what went into this build, and when

ABOUT THE MODEL IN THIS BUILD
-----------------------------
Run {run}, {synthetic}

The app shows a banner on every page whenever the checkpoint it is serving is not one
whose numbers may be reported.

FOR WHOEVER MAINTAINS THIS
--------------------------
The folder is generated, never edited by hand. Rebuild it from the repository with:

    python tasks.py portable --out <destination> --force

`app\\tasks.py` is the repository's own task runner, so `python\\python.exe app\\tasks.py
check-model` re-runs the preprocessing gate here. Targets that build or train
(`setup`, `check-versions`, `api`, `train`) expect a developer checkout with a `.venv` and
will refuse to run in this folder — that is correct, not a fault.
"""


class BuildError(RuntimeError):
    """Anything that should stop the build with a sentence rather than a traceback."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def mb(n: int) -> str:
    return f"{n / (1 << 20):.0f} MB"


# --------------------------------------------------------------------------- #
# destination safety
# --------------------------------------------------------------------------- #

def resolve_destination(out: Path, repo: Path, force: bool) -> Path:
    """Decide whether `out` may be built into, and clear it if it may.

    This function deletes a directory tree, so it is deliberately the only place that
    does and it refuses three separate ways. A destination inside the repository would
    put a ~1 GB artefact where rule 4 says artefacts never go; a destination that is
    not a previous build of this folder is somebody's data, and `--force` is not a
    licence to discover that the hard way.
    """
    out = out.resolve()
    repo = repo.resolve()

    if out == repo or repo in out.parents:
        raise BuildError(
            f"{out} is inside the repository — the portable folder is a build artefact "
            "(CLAUDE.md rule 4). Choose a destination outside it."
        )
    if out.parent == out:
        raise BuildError(f"{out} is a filesystem root")

    if not out.exists():
        return out

    if not out.is_dir():
        raise BuildError(f"{out} exists and is not a directory")

    if not any(out.iterdir()):
        return out

    finished = (out / LAUNCHER_NAME).is_file() and (out / MANIFEST_NAME).is_file()
    if not ((out / STAMP_NAME).is_file() or finished):
        raise BuildError(
            f"{out} is not empty and does not look like a previous portable build "
            f"(no {STAMP_NAME}, and no {LAUNCHER_NAME} beside {MANIFEST_NAME}). "
            "Refusing to delete it — choose another destination."
        )
    if not force:
        raise BuildError(f"{out} is a previous build — pass --force to replace it")

    print(f"  replacing the previous build in {out}")
    shutil.rmtree(out)
    return out


def claim(out: Path) -> Path:
    """Create the destination and stamp it as ours before anything large lands in it."""
    out.mkdir(parents=True, exist_ok=True)
    (out / STAMP_NAME).write_text(
        "Generated by `python tasks.py portable`. Deleting this file does not break the "
        "build; it only stops a later --force from recognising the folder.\n",
        encoding="utf-8",
    )
    return out


# --------------------------------------------------------------------------- #
# the interpreter
# --------------------------------------------------------------------------- #

def fetch_embed(cache: Path) -> tuple[Path, str]:
    """Download the embeddable zip once and keep it; return it and its digest.

    The digest is recorded in the manifest rather than pinned here. A pinned constant
    would be a claim about a file this repository does not host; a recorded one is a fact
    about the build that produced a given folder, which is what traceability needs.
    """
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / EMBED_ZIP

    if not archive.exists():
        print(f"  downloading {EMBED_URL}")
        partial = archive.with_suffix(".part")
        try:
            with urllib.request.urlopen(EMBED_URL, timeout=120) as response, \
                    partial.open("wb") as f:
                shutil.copyfileobj(response, f)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise BuildError(f"could not download {EMBED_URL}: {exc}") from exc
        partial.replace(archive)
    else:
        print(f"  reusing {archive}")

    digest = sha256(archive)
    print(f"  {EMBED_ZIP}  {mb(archive.stat().st_size)}  sha256 {digest[:16]}…")
    return archive, digest


def unpack_embed(archive: Path, python_dir: Path):
    python_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(python_dir)

    pth = python_dir / PTH_NAME
    if not pth.is_file():
        raise BuildError(f"{EMBED_ZIP} did not contain {PTH_NAME} — unexpected layout")
    pth.write_text(PTH_BODY, encoding="ascii")

    exe = python_dir / "python.exe"
    if not exe.is_file():
        raise BuildError(f"{EMBED_ZIP} did not contain python.exe — unexpected layout")


def freeze_constraints(pip_python: str, cache: Path) -> Path:
    """Pin the build to the versions the developer environment already resolved.

    `requirements-app.txt` pins the direct dependencies and says nothing about what torch
    and fastapi drag in behind them. Left to resolve freshly, pip puts *today's* pydantic,
    anyio and websockets into a field build whose test suite has only ever run against the
    developer environment's — a difference nobody would notice until the one afternoon it
    matters. A constraints file removes it without adding anything to the closure:
    constraints bind the version of a package that is installed, they never install one.
    """
    result = subprocess.run(
        [pip_python, "-m", "pip", "freeze", "--all"],
        capture_output=True, text=True, check=True,
    )
    # `pip freeze` also emits `-e` and URL lines for anything installed from a checkout.
    # They name no version, so they constrain nothing and would only make pip complain.
    pinned = sorted(
        line.strip()
        for line in result.stdout.splitlines()
        if "==" in line and not line.lstrip().startswith(("-", "#"))
    )
    if not pinned:
        raise BuildError(f"`pip freeze` from {pip_python} pinned nothing — is the venv empty?")

    path = cache / "constraints.txt"
    path.write_text("\n".join(pinned) + "\n", encoding="utf-8")
    print(f"  constraining {len(pinned)} packages to the developer environment")
    return path


def copy_vc_runtime(python_dir: Path) -> list[str]:
    """Put the Visual C++ runtime beside python.exe. Returns what was copied.

    The failure this prevents is invisible on the machine that builds: the DLLs are
    already in System32 here, so the self-check below passes, and the folder then dies on
    the first clean laptop with `ImportError: DLL load failed while importing cv2`.
    """
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    copied = []

    for name in VC_RUNTIME:
        target = python_dir / name
        if target.exists():
            continue
        source = system32 / name
        if source.is_file():
            shutil.copy2(source, target)
            copied.append(name)

    # msvcp140 is the one that is not optional: torch and cv2 both link the C++ standard
    # library, and the embeddable package does not carry it.
    if not (python_dir / "msvcp140.dll").is_file():
        raise BuildError(
            f"msvcp140.dll is in neither {system32} nor the interpreter folder, so this "
            "machine has no Visual C++ runtime to bundle and the build would only run "
            "where that runtime is already installed. Install the Visual C++ 2015-2022 "
            "redistributable and build again."
        )

    print(f"  bundled {len(copied)} Visual C++ runtime DLLs")
    return copied


def install_dependencies(
    pip_python: str, requirements: Path, constraints: Path, site_packages: Path
):
    """Install the app closure into the embedded interpreter's site-packages.

    Run through the developer venv's pip, which is the same version and platform as the
    embedded interpreter (see PYTHON_VERSION), so the wheels it resolves are the ones that
    will be imported. `--only-binary` because a source build would need a compiler that
    neither this machine nor the field machine is required to have.
    """
    site_packages.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            pip_python, "-m", "pip", "install",
            "--only-binary=:all:",
            "--target", str(site_packages),
            "-r", str(requirements),
            "-c", str(constraints),
        ],
        check=True,
    )


def prune(site_packages: Path) -> int:
    """Remove what only a compiler would want. Returns the bytes reclaimed."""
    before = dir_size(site_packages)

    for relative in PRUNE_DIRS:
        victim = site_packages.joinpath(*relative.split("/"))
        if victim.is_dir():
            shutil.rmtree(victim)
            print(f"  pruned {relative}")

    for path in site_packages.rglob("*"):
        if path.is_file() and path.suffix in PRUNE_SUFFIXES:
            path.unlink()

    reclaimed = before - dir_size(site_packages)
    print(f"  pruned {mb(reclaimed)} of build-time files")
    return reclaimed


# --------------------------------------------------------------------------- #
# the payload
# --------------------------------------------------------------------------- #

def _ignore(_dirpath: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name == "__pycache__"
        or name.endswith(".pyc")
        or name.startswith(JUNK_PREFIXES)
    }


def copy_payload(repo: Path, app_dir: Path, run_dir: Path, artefacts: tuple[str, ...]):
    """Mirror the repository layout into `app/`, with only what the server reads.

    The layout is the contract: `src/api.py` finds `config/` and `runs/` by walking up
    one directory from itself, so `app/` has to look like the repository root does. It
    holds no `data/` or `drafts/` — those are written on first use, by the app.
    """
    app_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(repo / "tasks.py", app_dir / "tasks.py")
    shutil.copytree(repo / "src", app_dir / "src", ignore=_ignore, dirs_exist_ok=True)
    shutil.copytree(repo / "site", app_dir / "site", ignore=_ignore, dirs_exist_ok=True)
    shutil.copytree(repo / "config", app_dir / "config", ignore=_ignore, dirs_exist_ok=True)

    destination = app_dir / "runs" / run_dir.name
    destination.mkdir(parents=True, exist_ok=True)
    for name in artefacts:
        shutil.copy2(run_dir / name, destination / name)

    # Written rather than copied: `--run` may pin a run that is not the repository's
    # latest, and the pointer has to name the run that actually travelled.
    (app_dir / "runs" / "latest.txt").write_text(f"{run_dir.name}\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #

def self_check(python_exe: Path, app_dir: Path):
    """Prove the folder works with the folder's own interpreter, not this one.

    It builds the real application object rather than importing a hand-written list of
    modules, and that is the whole point. A list is a guess about the dependency closure,
    and the first version of this build was shipped on such a guess: it imported cv2,
    torch and fastapi happily and had no scikit-learn, because nothing in `api.py`'s own
    import block mentions it — `dataset_api` -> `split` does. The folder passed every
    check here and died on the first request. `create_app` cannot be fooled that way: it
    imports what the server imports, and it runs the preprocessing gate while it is at it.
    """
    probe = "\n".join(
        [
            f"import sys; sys.path.insert(0, r'{app_dir / 'src'}')",
            "import cv2, numpy, torch, pillow_heif",
            "import api",
            f"application = api.create_app([], site_dir=r'{app_dir / 'site'}')",
            "serving = application.state.serving",
            "print('  python', sys.version.split()[0])",
            (
                "print('  torch', torch.__version__, '| cv2', cv2.__version__,"
                " '| numpy', numpy.__version__, '| pillow-heif ok')"
            ),
            (
                "print('  app built:', serving.run_dir.name, '|', len(serving.classes),"
                " 'classes |', serving.device.type)"
            ),
        ]
    )
    subprocess.run([str(python_exe), "-c", probe], check=True)
    subprocess.run([str(python_exe), str(app_dir / "tasks.py"), "check-model"], check=True)


# --------------------------------------------------------------------------- #
# the manifest
# --------------------------------------------------------------------------- #

def installed_packages(site_packages: Path) -> dict[str, str]:
    packages = {}
    for info in sorted(site_packages.glob("*.dist-info")):
        name, _, version = info.name[: -len(".dist-info")].rpartition("-")
        packages[name] = version
    return packages


def git_revision(repo: Path) -> dict[str, str | bool | None]:
    def git(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def write_manifest(out: Path, manifest: dict) -> Path:
    path = out / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# the build
# --------------------------------------------------------------------------- #

def build(
    *,
    repo: Path,
    out: Path,
    run_dir: Path,
    pip_python: str,
    artefacts: tuple[str, ...],
    cache: Path,
    force: bool = False,
) -> dict:
    """Assemble the folder and return the manifest that was written into it."""
    requirements = repo / "requirements-app.txt"
    if not requirements.is_file():
        raise BuildError(f"{requirements} not found")

    out = claim(resolve_destination(out, repo, force))
    python_dir = out / "python"
    app_dir = out / "app"
    site_packages = python_dir / "Lib" / "site-packages"

    print(f"\nBuilding {out}")

    print("\n[1/6] interpreter")
    archive, digest = fetch_embed(cache)
    unpack_embed(archive, python_dir)
    vc_runtime = copy_vc_runtime(python_dir)

    print("\n[2/6] dependencies")
    constraints = freeze_constraints(pip_python, cache)
    install_dependencies(pip_python, requirements, constraints, site_packages)

    print("\n[3/6] pruning")
    prune(site_packages)

    print("\n[4/6] payload")
    copy_payload(repo, app_dir, run_dir, artefacts)
    print(f"  run {run_dir.name}  ({', '.join(artefacts)})")

    print("\n[5/6] launcher")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    synthetic = metrics.get("synthetic", False)
    (out / LAUNCHER_NAME).write_text(LAUNCHER, encoding="ascii", newline="\r\n")
    (out / "README.txt").write_text(
        README.format(
            launcher=LAUNCHER_NAME,
            manifest=MANIFEST_NAME,
            run=run_dir.name,
            synthetic=(
                "trained on SYNTHETIC images. It demonstrates that the whole pipeline\n"
                "works end to end; its accuracy figures describe generated patterns, not a\n"
                "real plate, and no number this build shows may be quoted as a result."
                if synthetic
                else "trained on captured images. Its figures are the ones the run reports."
            ),
        ),
        # utf-8-sig, not utf-8: this is the file a teammate opens in Notepad, and the BOM
        # is what stops an editor guessing the code page and rendering the accents wrong.
        encoding="utf-8-sig",
        newline="\r\n",
    )

    print("\n[6/6] verifying")
    self_check(python_dir / "python.exe", app_dir)

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repository": git_revision(repo),
        "python": {
            "version": PYTHON_VERSION,
            "source": EMBED_URL,
            "sha256": digest,
            "vc_runtime": vc_runtime,
        },
        "run": {
            "name": run_dir.name,
            "synthetic": synthetic,
            "seed": metrics.get("seed"),
            "artefacts": list(artefacts),
        },
        "packages": installed_packages(site_packages),
        "size_bytes": {
            "python": dir_size(python_dir),
            "app": dir_size(app_dir),
        },
    }
    manifest["size_bytes"]["total"] = dir_size(out)
    write_manifest(out, manifest)

    print(f"\n  python  {mb(manifest['size_bytes']['python'])}")
    print(f"  app     {mb(manifest['size_bytes']['app'])}")
    print(f"  total   {mb(manifest['size_bytes']['total'])}")
    print(f"\nportable build OK — double-click {out / LAUNCHER_NAME}")
    return manifest
