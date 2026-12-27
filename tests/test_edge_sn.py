"""画像端の補正をしても、星ごとのS/Nが変わらないことの確認。

使い方: python tests/test_edge_sn.py
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from edge_calibration import PositionCorrection  # noqa: E402
from forced_photometry_full import run_forced_photometry  # noqa: E402

rng = np.random.default_rng(1)
size, gain, noise = 400, 1000.0, 0.01
grid = np.arange(60, 360, 70, dtype=float)
x, y = (a.ravel() for a in np.meshgrid(grid, grid))
yy, xx = np.mgrid[:size, :size]
image = rng.normal(0, noise, (size, size))
for px, py in zip(x, y):
    image += 0.1 * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * 1.3**2))
n = len(x)
gaia = Table({"source_id": np.arange(n), **{c: np.ones(n) for c in (
    "ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "ruwe")}})


def measure(correction):
    return run_forced_photometry(image, image, np.full_like(image, noise), gaia, x, y,
                                 3.0, 3.0, gain, correction).table


plain = measure(PositionCorrection(slope=0.0, intercept=1.0))
edge = measure(PositionCorrection(slope=-0.002, intercept=1.0))  # 端ほど大きく補正する
factor = np.asarray(edge["s_e"]) / np.asarray(plain["s_e"])
assert factor.max() > 1.5, "明るさの補正は、これまでどおり掛かること"
assert np.allclose(edge["sn"], plain["sn"]), "S/Nは補正で変わらないこと"
assert np.all(np.asarray(plain["sn"]) > 5)
print("すべて合格")
