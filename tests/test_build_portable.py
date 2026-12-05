"""Contract tests for `tools/build_portable.py` — the portable-folder builder.

Two properties are pinned here, and only two, because only two can destroy something.

**The destination rule.** `resolve_destination` is the one function in this repository
that calls `shutil.rmtree` on a path a human typed. A `--out` pointing at somebody's
documents folder must be refused, not discovered afterwards.

**The layout contract.** The whole reason the portable build is an embedded interpreter
rather than a frozen executable is that `Path(__file__).resolve().parents[1]` in `src/`
keeps working — so `app/` has to look like the repository root looks. That is not a
detail of the copy; it is the premise, and a test that does not hold it would let a tidier
payload layout ship an app that cannot find its own config.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from build_portable import (
    LAUNCHER_NAME,
    MANIFEST_NAME,
    BuildError,
    _ignore,
    claim,
    copy_payload,
    resolve_destination,
)

ARTEFACTS = ("config.json", "metrics.json", "history.csv", "model.pt")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository-shaped tree with only what `copy_payload` reads."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "site" / "js").mkdir(parents=True)
    (root / "config").mkdir()

    (root / "tasks.py").write_text("# task runner\n", encoding="utf-8")
    (root / "src" / "api.py").write_text("# the server\n", encoding="utf-8")
    (root / "src" / "preprocess.py").write_text("# the transforms\n", encoding="utf-8")
    (root / "site" / "index.html").write_text("<!-- home -->\n", encoding="utf-8")
    (root / "site" / "js" / "app.js").write_text("// app\n", encoding="utf-8")
    (root / "config" / "preprocess.json").write_text('{"version": "1.0"}\n', encoding="utf-8")

    for name in ("20260101-000000", "20260828-124602"):
        run_dir = root / "runs" / name
        run_dir.mkdir(parents=True)
        for artefact in ARTEFACTS:
            (run_dir / artefact).write_text(name, encoding="utf-8")
    (root / "runs" / "latest.txt").write_text("20260828-124602\n", encoding="utf-8")

    return root


def previous_build(path: Path) -> Path:
    """A finished build: the launcher and the manifest `resolve_destination` looks for."""
    path.mkdir(parents=True, exist_ok=True)
    (path / LAUNCHER_NAME).write_text("@echo off\n", encoding="ascii")
    (path / MANIFEST_NAME).write_text("{}\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# the destination rule
# --------------------------------------------------------------------------- #

def test_a_destination_inside_the_repository_is_refused(repo: Path):
    with pytest.raises(BuildError, match="inside the repository"):
        resolve_destination(repo / "build" / "portable", repo, force=True)


def test_the_repository_itself_is_refused(repo: Path):
    with pytest.raises(BuildError, match="inside the repository"):
        resolve_destination(repo, repo, force=True)


def test_a_directory_that_is_not_a_previous_build_is_never_deleted(repo: Path, tmp_path: Path):
    """The failure this whole function exists to prevent: --force onto real data."""
    documents = tmp_path / "Documents"
    documents.mkdir()
    thesis = documents / "tdr.docx"
    thesis.write_text("chapter one", encoding="utf-8")

    with pytest.raises(BuildError, match="does not look like a previous portable build"):
        resolve_destination(documents, repo, force=True)

    assert thesis.read_text(encoding="utf-8") == "chapter one"


def test_a_previous_build_survives_without_force(repo: Path, tmp_path: Path):
    out = previous_build(tmp_path / "Wittenberg-portable")

    with pytest.raises(BuildError, match="--force"):
        resolve_destination(out, repo, force=False)

    assert (out / LAUNCHER_NAME).exists()


def test_force_clears_a_previous_build(repo: Path, tmp_path: Path):
    out = previous_build(tmp_path / "Wittenberg-portable")
    (out / "python").mkdir()

    resolved = resolve_destination(out, repo, force=True)

    assert resolved == out.resolve()
    assert not out.exists()


def test_a_build_that_died_half_way_can_still_be_replaced(repo: Path, tmp_path: Path):
    """A crash leaves no manifest. The stamp is what keeps that from needing a human."""
    out = tmp_path / "Wittenberg-portable"
    claim(out)
    (out / "python").mkdir()
    assert not (out / MANIFEST_NAME).exists()

    assert resolve_destination(out, repo, force=True) == out.resolve()
    assert not out.exists()


def test_an_absent_or_empty_destination_is_accepted(repo: Path, tmp_path: Path):
    absent = tmp_path / "nowhere-yet"
    assert resolve_destination(absent, repo, force=False) == absent.resolve()

    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_destination(empty, repo, force=False) == empty.resolve()


# --------------------------------------------------------------------------- #
# the layout contract
# --------------------------------------------------------------------------- #

def test_the_payload_puts_config_and_runs_where_src_modules_look_for_them(repo: Path, tmp_path: Path):
    """`src/*.py` walk up one directory to find everything. Reproduce that walk."""
    app_dir = tmp_path / "out" / "app"
    copy_payload(repo, app_dir, repo / "runs" / "20260828-124602", ARTEFACTS)

    module_root = (app_dir / "src" / "api.py").resolve().parents[1]

    assert (module_root / "config" / "preprocess.json").is_file()
    assert (module_root / "runs" / "latest.txt").is_file()
    assert (module_root / "site" / "index.html").is_file()


def test_the_payload_carries_every_artefact_the_run_gate_requires(repo: Path, tmp_path: Path):
    app_dir = tmp_path / "out" / "app"
    copy_payload(repo, app_dir, repo / "runs" / "20260828-124602", ARTEFACTS)

    copied = app_dir / "runs" / "20260828-124602"
    assert copied.is_dir()
    for artefact in ARTEFACTS:
        assert (copied / artefact).is_file(), artefact


def test_the_pointer_names_the_pinned_run_not_the_repositorys_latest(repo: Path, tmp_path: Path):
    """`--run` pins an older run; shipping the repository's pointer would serve nothing."""
    app_dir = tmp_path / "out" / "app"
    copy_payload(repo, app_dir, repo / "runs" / "20260101-000000", ARTEFACTS)

    assert (app_dir / "runs" / "latest.txt").read_text(encoding="utf-8").strip() == "20260101-000000"
    assert not (app_dir / "runs" / "20260828-124602").exists()


def test_only_the_pinned_run_travels(repo: Path, tmp_path: Path):
    """A folder that carries every run carries every checkpoint — needless megabytes."""
    app_dir = tmp_path / "out" / "app"
    copy_payload(repo, app_dir, repo / "runs" / "20260828-124602", ARTEFACTS)

    shipped = sorted(p.name for p in (app_dir / "runs").iterdir() if p.is_dir())
    assert shipped == ["20260828-124602"]


def test_caches_and_resource_forks_are_left_behind():
    dropped = _ignore("src", ["api.py", "__pycache__", "api.pyc", "._index.html", "index.html"])

    assert "__pycache__" in dropped
    assert "api.pyc" in dropped
    assert "._index.html" in dropped
    assert "api.py" not in dropped
    assert "index.html" not in dropped
