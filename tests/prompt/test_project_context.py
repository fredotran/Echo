"""Tests for openjarvis.prompt.project_context."""

from __future__ import annotations

from pathlib import Path

from openjarvis.prompt.project_context import project_snapshot, readme_excerpt


def _make_tree(root: Path) -> None:
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg" / "mod.py").write_text("x = 1")
    (root / "src" / "pkg" / "helper.py").write_text("y = 2")
    (root / "tests").mkdir()
    (root / "tests" / "test_mod.py").write_text("def test_x(): pass")
    (root / "docs").mkdir()
    (root / "docs" / "guide.md").write_text("# Guide")
    (root / "README.md").write_text("# Demo\nA demo project.\n" + "filler\n" * 500)
    (root / "main.py").write_text("print('hi')")
    # Noise that must never appear.
    (root / ".hidden").mkdir()
    (root / ".hidden" / "secret.txt").write_text("nope")
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "node_modules" / "pkg" / "index.js").write_text("x")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"x")
    (root / "target").mkdir()
    (root / "target" / "out.o").write_text("x")


class TestProjectSnapshot:
    def test_top_level_lists_all_visible_entries(self, tmp_path: Path):
        _make_tree(tmp_path)
        snap = project_snapshot(tmp_path)

        for name in ("src/", "tests/", "docs/", "README.md", "main.py"):
            assert name in snap
        # Priority dirs come before plain files.
        assert snap.index("src/") < snap.index("README.md")

    def test_noise_dirs_are_skipped(self, tmp_path: Path):
        _make_tree(tmp_path)
        snap = project_snapshot(tmp_path)

        for noise in (".hidden", "node_modules", "__pycache__", "target"):
            assert noise not in snap

    def test_source_container_children_are_expanded(self, tmp_path: Path):
        _make_tree(tmp_path)
        snap = project_snapshot(tmp_path)

        assert "src/: pkg/" in snap
        assert "src/pkg/:" in snap
        assert "mod.py" in snap and "helper.py" in snap
        # tests/ is not a pure source container: one-line summary only.
        assert "tests/: test_mod.py" in snap
        assert "tests/test_mod.py:" not in snap

    def test_directory_marker_slash(self, tmp_path: Path):
        _make_tree(tmp_path)
        snap = project_snapshot(tmp_path)

        # Directories get a trailing slash, files do not.
        assert "docs/" in snap
        assert "guide.md" in snap

    def test_missing_or_file_root_returns_empty(self, tmp_path: Path):
        assert project_snapshot(tmp_path / "does-not-exist") == ""
        f = tmp_path / "file.txt"
        f.write_text("x")
        assert project_snapshot(f) == ""

    def test_empty_directory(self, tmp_path: Path):
        assert project_snapshot(tmp_path) == ""

    def test_top_level_cap(self, tmp_path: Path):
        for i in range(60):
            (tmp_path / f"f{i:02d}.txt").write_text("x")
        snap = project_snapshot(tmp_path)

        assert "… 20 more" in snap

    def test_children_cap(self, tmp_path: Path):
        src = tmp_path / "src"
        src.mkdir()
        for i in range(30):
            (src / f"mod{i:02d}.py").write_text("x")
        snap = project_snapshot(tmp_path)

        assert "src/:" in snap
        assert "… 16 more" in snap


class TestReadmeExcerpt:
    def test_first_readme_candidate_wins(self, tmp_path: Path):
        # README.md is the first candidate; readme.md the last fallback.
        (tmp_path / "readme.md").write_text("lowercase content")
        assert readme_excerpt(tmp_path) == "lowercase content"
        (tmp_path / "README.rst").write_text("rst content")
        assert readme_excerpt(tmp_path) == "rst content"
        (tmp_path / "README.md").write_text("md content")
        assert readme_excerpt(tmp_path) == "md content"

    def test_markdown_readme(self, tmp_path: Path):
        (tmp_path / "README.md").write_text("# Title\nbody")
        assert readme_excerpt(tmp_path) == "# Title\nbody"

    def test_truncates_long_readme(self, tmp_path: Path):
        (tmp_path / "README.md").write_text("x" * 5000)
        out = readme_excerpt(tmp_path)
        assert out.endswith("\n…")
        assert len(out) < 1300

    def test_missing_readme(self, tmp_path: Path):
        assert readme_excerpt(tmp_path) == ""

    def test_empty_readme(self, tmp_path: Path):
        (tmp_path / "README.md").write_text("   \n  ")
        assert readme_excerpt(tmp_path) == ""
