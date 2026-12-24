"""flat2枚の差の分散から e-/ADU を実測し、ヘッダのEGAINSAVと比べる。bias差から読み出しノイズも出す。
あわせてG450のflat 77msと149msの形の違いを見る。"""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
raw = Path(sys.argv[1])
load = lambda s, k=None: [fits.getdata(p).astype(np.float32) for p in sorted((raw / s).glob("*.fits"))[:k]]
rv = lambda a: (1.4826 * np.median(np.abs(a - np.median(a)))) ** 2
def egs(s): return fits.getheader(sorted((raw / s).glob("*.fits"))[0])["EGAINSAV"]
sl = (slice(302, 802), slice(554, 1054))
bias = {g: np.median(np.stack(load(f"bias-0.01ms-{g}")), axis=0) for g in (400, 450)}
bias[500] = bias[450]
def gain(s, g):
    f = load(s, 15); vals = []
    for a, b in zip(f[::2], f[1::2]):
        a, b = a[sl], b[sl]
        m1, m2 = np.median(a - bias[g][sl]), np.median(b - bias[g][sl])
        d = a / m1 - b / m2                     # 枚ごとの明るさの差を除く
        m = (m1 + m2) / 2
        vals.append(m / (np.var(d[np.abs(d - np.median(d)) < 6 * np.sqrt(rv(d) + 1e-12)]) * m * m / 2))
    print(f"{s:20s} e-/ADU 実測={np.mean(vals):.5f}±{np.std(vals)/np.sqrt(len(vals)):.5f} ヘッダ={egs(s):.5f} 比={np.mean(vals)/egs(s):.3f} level={m:.0f}")
for s, g in [("flat-254ms-400-3", 400), ("flat-149ms-450-3", 450), ("flat-77ms-450-4", 450), ("flat-79ms-500-3", 500)]:
    gain(s, g)
for g in (400, 450):
    f = load(f"bias-0.01ms-{g}", 2); s = np.sqrt(np.var(f[0] - f[1]) / 2)
    print(f"bias G{g}: 読み出しノイズ {s:.1f} ADU = {s*egs(f'bias-0.01ms-{g}'):.2f} e-")
def master(s, g):
    m = np.mean(np.stack(load(s)), axis=0) - bias[g]; return m / np.median(m)
def binned(a, n=100):
    a = a[:1100, :1600]; return np.median(a.reshape(11, 100, 16, 100).transpose(0, 2, 1, 3).reshape(11, 16, -1), axis=2)
a77, a149 = master("flat-77ms-450-4", 450), master("flat-149ms-450-3", 450)
a400, a500 = master("flat-254ms-400-3", 400), master("flat-79ms-500-3", 500)
for n, x in [("149/77", a149 / a77), ("254(G400)/77", a400 / a77), ("79(G500)/77", a500 / a77), ("254(G400)/149", a400/a149), ("79(G500)/149", a500/a149)]:
    b = binned(x); print(f"flatの比 {n}: 最小{b.min():.4f} 最大{b.max():.4f} 標準偏差{b.std():.4f}")
