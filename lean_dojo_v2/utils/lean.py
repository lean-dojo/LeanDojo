"""
Utility functions for Lean version management and compatibility checking.
"""

import re
from pathlib import Path

from lean_dojo_v2.utils.constants import LEAN4_BUILD_DIR, LEAN4_PACKAGES_DIR

# Regex pattern for parsing Lean 4 toolchain versions
# Support leanprover/lean4:v4.x.x, leanprover/lean4-nightly:nightly-YYYY-MM-DD
_LEAN4_VERSION_REGEX = re.compile(r"leanprover/lean4(-nightly)?:(?P<version>.+)")
_LEAN4_DEFAULT_REGEX = re.compile(r"^\s*lean4\s*$")
# Parses "v4.37.0" or "v4.37.0-rc1" into its numeric parts
_LEAN4_RELEASE_REGEX = re.compile(r"v(\d+)\.(\d+)\.(\d+)(?:-.+)?")

# Supported Lean versions, inclusive, as (major, minor). Every patch release
# and release candidate of a supported minor version is accepted. Keep
# LATEST_SUPPORTED_LEAN_VERSION in step with the toolchain in external_api/.
MIN_SUPPORTED_LEAN_VERSION = (4, 3)
MAX_SUPPORTED_LEAN_VERSION = (4, 37)
LATEST_SUPPORTED_LEAN_VERSION = "v4.37.0"


def get_lean4_version_from_config(toolchain: str) -> str:
    """Return the required Lean version given a ``lean-toolchain`` config."""
    toolchain = toolchain.strip()
    if _LEAN4_DEFAULT_REGEX.fullmatch(toolchain):
        return LATEST_SUPPORTED_LEAN_VERSION
    m = _LEAN4_VERSION_REGEX.fullmatch(toolchain)
    if m is None:
        raise ValueError(
            f"Invalid lean-toolchain config: {toolchain!r}. "
            "Expected: leanprover/lean4:v4.x.x, leanprover/lean4-nightly:nightly-*, or lean4"
        )
    v = m["version"]
    if (
        not v.startswith("v")
        and not v.startswith("nightly-")
        and v
        and v[0].isnumeric()
    ):
        v = "v" + v
    return v


def is_supported_version(v: str) -> bool:
    """
    Check if ``v`` is between ``MIN_SUPPORTED_LEAN_VERSION`` and
    ``MAX_SUPPORTED_LEAN_VERSION`` (inclusive, any patch or release candidate).

    Nightly toolchains (``nightly-YYYY-MM-DD``) and anything that is not a
    ``vMAJOR.MINOR.PATCH`` release are not supported.

    Note: Lean versions are generally not backwards-compatible. Also, the Lean FRO
    keeps bumping the default versions of repos to the latest version, which is
    not necessarily the latest stable version. So, we need to be careful about
    what we choose to support.
    """
    m = _LEAN4_RELEASE_REGEX.fullmatch(v.strip())
    if m is None:
        return False
    major, minor = int(m[1]), int(m[2])
    return MIN_SUPPORTED_LEAN_VERSION <= (major, minor) <= MAX_SUPPORTED_LEAN_VERSION


def _from_lean_path(root_dir: Path, path: Path, repo, ext: str) -> Path:
    assert path.suffix == ".lean"
    if path.is_absolute():
        path = path.relative_to(root_dir)

    assert root_dir.name != "lean4"
    if path.is_relative_to(LEAN4_PACKAGES_DIR / "lean4/src/lean/lake"):
        # E.g., "lake-packages/lean4/src/lean/lake/Lake/CLI/Error.lean"
        p = path.relative_to(LEAN4_PACKAGES_DIR / "lean4/src/lean/lake")
        return LEAN4_PACKAGES_DIR / "lean4/lib/lean" / p.with_suffix(ext)
    elif path.is_relative_to(LEAN4_PACKAGES_DIR / "lean4/src"):
        # E.g., "lake-packages/lean4/src/lean/Init.lean"
        p = path.relative_to(LEAN4_PACKAGES_DIR / "lean4/src").with_suffix(ext)
        return LEAN4_PACKAGES_DIR / "lean4/lib" / p
    elif path.is_relative_to(LEAN4_PACKAGES_DIR):
        # E.g., "lake-packages/std/Std.lean"
        p = path.relative_to(LEAN4_PACKAGES_DIR).with_suffix(ext)
        repo_name = p.parts[0]
        return (
            LEAN4_PACKAGES_DIR
            / repo_name
            / LEAN4_BUILD_DIR
            / "ir"
            / p.relative_to(repo_name)
        )
    else:
        # E.g., "Mathlib/LinearAlgebra/Basics.lean"
        return LEAN4_BUILD_DIR / "ir" / path.with_suffix(ext)


def to_xml_path(root_dir: Path, path: Path, repo) -> Path:
    return _from_lean_path(root_dir, path, repo, ext=".trace.xml")


def to_dep_path(root_dir: Path, path: Path, repo) -> Path:
    return _from_lean_path(root_dir, path, repo, ext=".dep_paths")


def to_json_path(root_dir: Path, path: Path, repo) -> Path:
    return _from_lean_path(root_dir, path, repo, ext=".ast.json")


def to_lean_path(root_dir: Path, path: Path, repo) -> Path:
    if path.is_absolute():
        path = path.relative_to(root_dir)

    if path.suffix in (".xml", ".json"):
        path = path.with_suffix("").with_suffix(".lean")
    else:
        assert path.suffix == ".dep_paths"
        path = path.with_suffix(".lean")

    assert root_dir.name != "lean4"
    if path == LEAN4_PACKAGES_DIR / "lean4/lib/lean/Lake.lean":
        return LEAN4_PACKAGES_DIR / "lean4/src/lean/lake/Lake.lean"
    elif path == LEAN4_PACKAGES_DIR / "lean4/lib/lean/LakeMain.lean":
        return LEAN4_PACKAGES_DIR / "lean4/src/lean/lake/LakeMain.lean"
    elif path.is_relative_to(LEAN4_PACKAGES_DIR / "lean4/lib/lean/Lake"):
        # E.g., "lake-packages/lean4/lib/lean/Lake/Util/List.lean"
        p = path.relative_to(LEAN4_PACKAGES_DIR / "lean4/lib/lean/Lake")
        return LEAN4_PACKAGES_DIR / "lean4/src/lean/lake/Lake" / p
    elif path.is_relative_to(LEAN4_PACKAGES_DIR / "lean4/lib"):
        # E.g., "lake-packages/lean4/lib/lean/Init.lean"
        p = path.relative_to(LEAN4_PACKAGES_DIR / "lean4/lib")
        return LEAN4_PACKAGES_DIR / "lean4/src" / p
    elif path.is_relative_to(LEAN4_PACKAGES_DIR):
        # E.g., "lake-packages/std/build/ir/Std.lean"
        p = path.relative_to(LEAN4_PACKAGES_DIR)
        repo_name = p.parts[0]
        return (
            LEAN4_PACKAGES_DIR
            / repo_name
            / p.relative_to(Path(repo_name) / LEAN4_BUILD_DIR / "ir")
        )
    else:
        # E.g., ".lake/build/ir/Mathlib/LinearAlgebra/Basics.lean" or "build/ir/Mathlib/LinearAlgebra/Basics.lean"
        assert path.is_relative_to(LEAN4_BUILD_DIR / "ir"), path
        return path.relative_to(LEAN4_BUILD_DIR / "ir")
    assert major == 4 and minor == min_version and patch == 0
    return True
