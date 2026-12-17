import os
from unittest.mock import Mock

import pytest

# lean_dojo_v2.utils.constants refuses to import unless the variable is set.
# An empty value keeps other modules from trying to authenticate with it.
os.environ.setdefault("GITHUB_ACCESS_TOKEN", "")

from github.GithubException import GithubException  # noqa: E402
from github.Repository import Repository  # noqa: E402

from lean_dojo_v2.lean_dojo.data_extraction.lean import _to_commit_hash  # noqa: E402


def _github_repo(error=None, sha="a" * 40):
    repo = Mock(spec=Repository)
    repo.name = "lean4"
    if error is None:
        repo.get_commit.return_value = Mock(sha=sha)
    else:
        repo.get_commit.side_effect = error
    return repo


def test_resolves_label_to_sha():
    assert _to_commit_hash(_github_repo(), "v4.37.0") == "a" * 40


@pytest.mark.parametrize("status", [404, 422])
def test_unknown_ref_is_value_error(status):
    repo = _github_repo(GithubException(status, {"message": "No commit found"}))
    with pytest.raises(ValueError, match="Invalid tag or branch"):
        _to_commit_hash(repo, "v9.9.9")


@pytest.mark.parametrize("status", [403, 429])
def test_rate_limit_is_not_reported_as_invalid_ref(status):
    repo = _github_repo(
        GithubException(status, {"message": "This endpoint is temporarily being throttled."})
    )
    with pytest.raises(RuntimeError) as info:
        _to_commit_hash(repo, "v4.37.0")
    assert not isinstance(info.value, ValueError)
    assert str(status) in str(info.value)
    assert "throttled" in str(info.value)
    assert "GITHUB_ACCESS_TOKEN" in str(info.value)


def test_server_error_is_runtime_error_without_token_hint():
    repo = _github_repo(GithubException(502, {"message": "Bad Gateway"}))
    with pytest.raises(RuntimeError) as info:
        _to_commit_hash(repo, "v4.37.0")
    assert "502" in str(info.value)
    assert "GITHUB_ACCESS_TOKEN" not in str(info.value)
