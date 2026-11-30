"""Unit tests for the `bilinear_cell` interpolation (mxalign.interpolations.bilinear_cell).

Runs standalone (``python tests/test_bilinear_cell.py``), like test_spread_skill.py.
"""
import sys
import traceback

import numpy as np

from mxalign.interpolations.bilinear_cell import BilinearCellInterpolator
from mxalign.interpolations.bilinear_cell import bilinear_cell_weights
from mxalign.interpolations.registry import available_interpolations

NY, NX = 5, 6
LAT, LON = np.meshgrid(np.linspace(50.0, 54.0, NY), np.linspace(0.0, 5.0, NX), indexing="ij")  # 1-degree cells
ST_LAT = np.array([51.5, 50.0, 54.0, 49.0, 52.25])
ST_LON = np.array([2.25, 0.0, 5.0, 2.0, 4.9])  # the 4th station is south of the grid


def test_registered():
    assert "bilinear_cell" in available_interpolations()


def test_linear_field_exact_and_outside_dropped():
    W, inside = bilinear_cell_weights(LAT.ravel(), LON.ravel(), ST_LAT, ST_LON, (NY, NX))
    assert inside.tolist() == [True, True, True, False, True]
    assert W.shape == (4, NY * NX)
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)
    field = 3.0 * LAT.ravel() - 2.0 * LON.ravel()  # bilinear interpolation is exact for a linear field
    np.testing.assert_allclose(W @ field, 3.0 * ST_LAT[inside] - 2.0 * ST_LON[inside], atol=1e-9)


def test_cell_and_weights():
    W, _ = bilinear_cell_weights(LAT.ravel(), LON.ravel(), ST_LAT[:1], ST_LON[:1], (NY, NX))
    row = W.getrow(0)  # (51.5 N, 2.25 E): cell with lower-left node (row 1, column 2), s = 0.25, t = 0.5
    weights = dict(zip(row.indices.tolist(), row.data.tolist()))
    expected = {1 * NX + 2: 0.375, 1 * NX + 3: 0.125, 2 * NX + 2: 0.375, 2 * NX + 3: 0.125}
    assert set(weights) == set(expected)
    for k, w in expected.items():
        assert abs(weights[k] - w) < 1e-12


def test_errors():
    try:
        bilinear_cell_weights(LAT.ravel(), LON.ravel(), ST_LAT, ST_LON, (NY, NX + 1))
    except ValueError as error:
        assert "needs" in str(error)
    else:
        raise AssertionError("a wrong shape must raise")
    try:
        BilinearCellInterpolator(target_dataset=None)
    except ValueError as error:
        assert "shape" in str(error)
    else:
        raise AssertionError("a missing shape must raise")


def _main():
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
        else:
            print(f"ok    {fn.__name__}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
