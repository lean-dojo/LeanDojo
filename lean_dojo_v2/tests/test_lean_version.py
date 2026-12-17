import os

import pytest

# lean_dojo_v2.utils.constants refuses to import unless the variable is set.
# An empty value keeps other modules from trying to authenticate with it.
os.environ.setdefault("GITHUB_ACCESS_TOKEN", "")

from lean_dojo_v2.utils.lean import (  # noqa: E402
    LATEST_SUPPORTED_LEAN_VERSION,
    get_lean4_version_from_config,
    is_supported_version,
)


@pytest.mark.parametrize(
    "toolchain, expected",
    [
        ("leanprover/lean4:v4.37.0", "v4.37.0"),
        ("leanprover/lean4:v4.37.0\n", "v4.37.0"),
        ("leanprover/lean4:4.16.0", "v4.16.0"),
        ("leanprover/lean4:v4.38.0-rc1", "v4.38.0-rc1"),
        ("leanprover/lean4-nightly:nightly-2026-01-01", "nightly-2026-01-01"),
        ("lean4", LATEST_SUPPORTED_LEAN_VERSION),
    ],
)
def test_get_lean4_version_from_config(toolchain, expected):
    assert get_lean4_version_from_config(toolchain) == expected


def test_get_lean4_version_from_config_rejects_garbage():
    with pytest.raises(ValueError):
        get_lean4_version_from_config("not-a-toolchain")


@pytest.mark.parametrize(
    "version",
    [
        "v4.3.0",
        "v4.3.1",
        "v4.16.0",
        "v4.29.1",
        "v4.30.1",
        "v4.30.2",
        "v4.33.0",
        "v4.33.1",
        "v4.33.0-rc1",
        "v4.37.0",
        "v4.37.1",
        "v4.37.0-rc2",
    ],
)
def test_supported_versions(version):
    assert is_supported_version(version) is True


@pytest.mark.parametrize(
    "version",
    [
        "v4.2.0",
        "v4.2.9-rc1",
        "v3.50.0",
        "v4.38.0",
        "v4.38.0-rc1",
        "v5.0.0",
        "nightly-2026-01-01",
        "4.16.0",
        "v4.16",
        "latest",
        "",
    ],
)
def test_unsupported_versions(version):
    assert is_supported_version(version) is False


def test_latest_supported_version_is_supported():
    assert is_supported_version(LATEST_SUPPORTED_LEAN_VERSION) is True
