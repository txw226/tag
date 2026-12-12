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


def _imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


@pytest.mark.parametrize("package", ["filtering", "propagation"])
def test_core_packages_never_import_viz(package: str) -> None:
    files = sorted((SRC / package).rglob("*.py"))
    assert files
    for path in files:
        offenders = {m for m in _imported_modules(path) if m == "tag.viz" or m.startswith("tag.viz.")}
        assert not offenders, f"{path} imports {offenders}"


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
