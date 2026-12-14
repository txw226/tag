import ast
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from tag.propagation import TwoBodyOrbit
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s
SRC = Path(__file__).resolve().parents[2] / "src" / "tag"


# ADR 0001: which tag subpackages each subpackage may import (besides itself).
_ALLOWED_IMPORTS = {
    "propagation": set(),
    "filtering": {"propagation"},
    "mission": {"propagation", "filtering"},
    "viz": {"propagation", "filtering", "mission"},
}


def _imported_modules(path: Path) -> set[str]:
    package = ".".join(path.relative_to(SRC.parent).with_suffix("").parts[:-1])
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = [] if node.module is None else [node.module]
            if node.level:  # relative: resolve against the file's package
                parts = package.split(".")[: len(package.split(".")) - node.level + 1] + parts
            module = ".".join(parts)
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)  # `from tag import viz`
    return names


def _tag_subpackage(module: str) -> str | None:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[0] == "tag" else None


def test_import_rules_cover_every_subpackage() -> None:
    subpackages = {p.name for p in SRC.iterdir() if (p / "__init__.py").is_file()}
    assert subpackages <= _ALLOWED_IMPORTS.keys()


@pytest.mark.parametrize("package", sorted(_ALLOWED_IMPORTS))
def test_subpackages_import_only_what_adr_0001_allows(package: str) -> None:
    allowed = _ALLOWED_IMPORTS[package] | {package}
    for path in sorted((SRC / package).rglob("*.py")):
        imported = {_tag_subpackage(m) for m in _imported_modules(path)}
        offenders = imported - allowed - {None}
        assert not offenders, f"{path} imports tag.{offenders} (ADR 0001)"


def _truth(ts: np.ndarray) -> np.ndarray:
    return TwoBodyOrbit(LEO).propagate_many(ts)


def test_scene_rejects_a_naive_epoch() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        Scene(datetime(2026, 12, 11, 12, 0), np.arange(3.0))


@pytest.mark.parametrize(
    "ts",
    [np.array([0.0, 10.0, 10.0]), np.array([0.0, 20.0, 10.0]), np.array([0.0, np.nan, 20.0])],
    ids=["repeated", "decreasing", "nan"],
)
def test_scene_rejects_times_that_are_not_finite_and_strictly_increasing(ts: np.ndarray) -> None:
    with pytest.raises(ValueError, match="ts"):
        Scene(EPOCH, ts)


def test_scene_rejects_non_1d_or_empty_times() -> None:
    with pytest.raises(ValueError, match="ts"):
        Scene(EPOCH, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="ts"):
        Scene(EPOCH, np.array([]))


@pytest.mark.parametrize("shape", [(4, 6), (5, 3), (5,)])
def test_add_rejects_a_truth_of_the_wrong_shape(shape: tuple[int, ...]) -> None:
    scene = Scene(EPOCH, np.arange(5.0))
    with pytest.raises(ValueError, match=r"truth.*\(5, 6\)"):
        scene.add("a", truth=np.zeros(shape))


def test_add_rejects_a_non_finite_truth() -> None:
    ts = np.arange(5.0)
    truth = _truth(ts)
    truth[2, 1] = np.nan
    with pytest.raises(ValueError, match="truth"):
        Scene(EPOCH, ts).add("a", truth=truth)


def test_add_rejects_a_duplicate_name() -> None:
    ts = np.arange(5.0)
    scene = Scene(EPOCH, ts)
    scene.add("a", truth=_truth(ts))
    with pytest.raises(ValueError, match="'a'"):
        scene.add("a", truth=_truth(ts))


def test_add_rejects_an_empty_name() -> None:
    ts = np.arange(5.0)
    with pytest.raises(ValueError, match="name"):
        Scene(EPOCH, ts).add("", truth=_truth(ts))


@pytest.mark.parametrize("name", [1, None, b"a"], ids=["int", "none", "bytes"])
def test_a_non_str_name_is_a_type_error_for_satellites_and_virtual_chiefs(name: object) -> None:
    ts = np.arange(5.0)
    scene = Scene(EPOCH, ts)
    with pytest.raises(TypeError, match="str"):
        scene.add(name, truth=_truth(ts))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="str"):
        scene.add_virtual_chief(name, _truth(ts))  # type: ignore[arg-type]


def test_an_empty_virtual_chief_name_is_a_value_error() -> None:
    ts = np.arange(5.0)
    with pytest.raises(ValueError, match="name"):
        Scene(EPOCH, ts).add_virtual_chief("", _truth(ts))


def test_bad_times_and_states_are_reported_by_index_like_an_ephemeris() -> None:
    with pytest.raises(ValueError, match="index 1"):
        Scene(EPOCH, np.array([0.0, np.nan, 2.0]))
    with pytest.raises(ValueError, match="index 2"):
        Scene(EPOCH, np.array([0.0, 2.0, 1.0]))
    ts = np.arange(5.0)
    truth = _truth(ts)
    truth[3, 4] = np.inf
    with pytest.raises(ValueError, match=r"'a' truth.*row 3"):
        Scene(EPOCH, ts).add("a", truth=truth)
    truth[3] = np.nan  # an all-NaN row is "no state" in an ephemeris, but a truth or virtual chief has every state
    with pytest.raises(ValueError, match=r"'a' truth.*row 3"):
        Scene(EPOCH, ts).add("a", truth=truth)
    with pytest.raises(ValueError, match=r"'vc' states.*row 3"):
        Scene(EPOCH, ts).add_virtual_chief("vc", truth)
