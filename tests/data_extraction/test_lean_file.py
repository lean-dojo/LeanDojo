from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from lean_dojo.data_extraction.lean import LeanFile, Pos


def test_slice_offset_at_eof_with_trailing_newline():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for source in (
            "#check Nat",
            "#check Nat\n",
            "line1\nline2\n",
            "#check Nat\n\n",
        ):
            rel = Path("X.lean")
            (root / rel).write_bytes(source.encode("utf-8"))
            f = LeanFile(root, rel)
            end = f.offset(f.start_pos, len(source))
            assert f[f.start_pos : end] == source
            assert f[:end] == source


def test_slice_and_offset_on_eof_sentinel_after_newline():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rel = Path("X.lean")
        source = "#check Nat\n"
        (root / rel).write_bytes(source.encode("utf-8"))
        f = LeanFile(root, rel)

        eof = f.offset(f.start_pos, len(source))
        assert eof == Pos(2, 1)
        assert f.offset(eof, 0) == eof
        assert f[eof:eof] == ""
        assert f[Pos(1, 8) : eof] == "Nat\n"
        assert f[Pos(1, 11) : eof] == "\n"

        with pytest.raises(ValueError):
            f.offset(eof, 1)
        with pytest.raises(IndexError):
            _ = f[Pos(1, 1) : Pos(2, 2)]
        with pytest.raises(IndexError):
            _ = f[Pos(2, 2) : Pos(2, 2)]


def test_eof_past_end_without_trailing_newline_still_raises():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rel = Path("NoNewline.lean")
        (root / rel).write_bytes(b"#check Nat")
        f = LeanFile(root, rel)

        assert f.endwith_newline is False
        with pytest.raises(IndexError):
            _ = f[Pos(1, 1) : Pos(2, 1)]
        with pytest.raises(IndexError):
            _ = f[Pos(2, 1) : Pos(2, 1)]


def test_empty_lean_file():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rel = Path("Empty.lean")
        (root / rel).write_bytes(b"")
        f = LeanFile(root, rel)

        assert f.endwith_newline is False
        assert f.offset(f.start_pos, 0) == Pos(1, 1)
        assert f[f.start_pos : f.end_pos] == ""
        assert f[:] == ""
