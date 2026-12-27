"""背景ノイズの倍率(実測/式)が、画素の混ざりを正しくとらえることの確認。

使い方: python tests/test_noise_scale.py
"""
import sys
from pathlib import Path

import numpy as np
from photutils.aperture import CircularAperture
from scipy.ndimage import shift

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from forced_photometry_full import measure_noise_scale  # noqa: E402

rng = np.random.default_rng(2)
size, r = 500, 2.0
x, y = rng.uniform(0, size, (2, 150))
rms = np.ones((size, size))


def scale(image, xs=x, ys=y):
    return measure_noise_scale(image, rms, xs, ys, r, 3.0, 9.0, 15.0)


# 画素が混ざっていないノイズなら、ほぼ1
white = rng.normal(0, 1, (size, size))
k, n = scale(white)
assert n == 3000 and abs(k - 1) < 0.06, k

# 半画素ずらす補間で混ぜると、別に測った合計のばらつきと同じだけ大きくなる
mixed = shift(white, (0.5, 0.5), order=1, mode="wrap")
k, _ = scale(mixed)
pts = rng.uniform(30, size - 30, (4000, 2))
expected = CircularAperture(pts, r).do_photometry(mixed)[0].std() / (mixed.std() * np.sqrt(np.pi * r**2))
assert k > 1.3 and abs(k / expected - 1) < 0.08, (k, expected)

# 星が多すぎて空いた場所がないときは、補正しない
gx, gy = (a.ravel() for a in np.meshgrid(np.arange(0, size, 5.0), np.arange(0, size, 5.0)))
k, n = scale(white, gx, gy)
assert k == 1.0 and n < 200
print("すべて合格")
