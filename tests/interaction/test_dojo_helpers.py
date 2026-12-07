from types import SimpleNamespace
import pytest

from lean_dojo.interaction.dojo import (
    Dojo,
    DojoCrashError,
    _remove_lakefile_olean,
)


def test_remove_lakefile_olean_targets_repo_dir(tmp_path, monkeypatch):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    (caller_dir / "lakefile.olean").write_text("caller")
    (caller_dir / ".lake").mkdir()
    (caller_dir / ".lake" / "lakefile.olean").write_text("caller-nested")

    repo_dir = tmp_path / "traced_repo"
    repo_dir.mkdir()
    (repo_dir / "lakefile.olean").write_text("stale")
    (repo_dir / ".lake").mkdir()
    (repo_dir / ".lake" / "lakefile.olean").write_text("stale-nested")

    monkeypatch.chdir(caller_dir)
    _remove_lakefile_olean(repo_dir)

    assert not (repo_dir / "lakefile.olean").exists()
    assert not (repo_dir / ".lake" / "lakefile.olean").exists()
    assert (caller_dir / "lakefile.olean").exists()
    assert (caller_dir / ".lake" / "lakefile.olean").exists()


def test_check_alive_handles_signal_termination():
    dojo = object.__new__(Dojo)
    dojo.proc = SimpleNamespace(isalive=lambda: False, exitstatus=None, signalstatus=9)
    with pytest.raises(DojoCrashError, match="OOM"):
        dojo._check_alive()

    dojo.proc = SimpleNamespace(isalive=lambda: False, exitstatus=None, signalstatus=15)
    with pytest.raises(DojoCrashError, match="Terminated by signal: 15"):
        dojo._check_alive()
