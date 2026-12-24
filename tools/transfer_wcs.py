"""同じ視野の解析済み画像のWCSを、星の位置合わせで各スタック画像に移す(ネットワーク不要)。
検証: Gaia星(12<G<14.5)の予測位置と実測重心の残差。
python transfer_wcs.py 基準solved.fits gaia.csv stacked_dir solved_dir SET..."""
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from photutils.centroids import centroid_sources, centroid_2dg, centroid_com
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor

def stars(d, n=600):
    _, med, sd = sigma_clipped_stats(d, sigma=3)
    t = DAOStarFinder(threshold=8 * sd, fwhm=3.7)(d - med)
    t.sort("flux"); t = t[::-1][:n]
    cx = "xcentroid" if "xcentroid" in t.colnames else "x_centroid"
    cy = "ycentroid" if "ycentroid" in t.colnames else "y_centroid"
    return np.column_stack([t[cx], t[cy]])

def shift_guess(a, b):                       # 位置の差の投票で平行移動を出す
    d = (b[:250, None] - a[None, :250]).reshape(-1, 2)
    d = d[np.all(np.abs(d) < 400, axis=1)]
    n = np.array([len(v) for v in cKDTree(d).query_ball_point(d, 2.0)])
    k = np.argmax(n); return d[np.hypot(*(d - d[k]).T) < 2].mean(0), int(n[k])

def solve(args):
    name, ref, gaia, sdir, odir = args
    rh, rd = fits.getheader(ref), fits.getdata(ref).astype(float)
    nh, nd = fits.getheader(f"{sdir}/{name}.fit"), fits.getdata(f"{sdir}/{name}.fit").astype(float)
    a, b = stars(rd), stars(nd)
    s, votes = shift_guess(a, b)
    A, t = np.eye(2), s
    for tol in (4, 2, 1, 1):
        dist, j = cKDTree(b).query(a @ A.T + t); ok = dist < tol
        X = np.column_stack([a[ok], np.ones(ok.sum())])
        P = np.linalg.lstsq(X, b[j[ok]], rcond=None)[0]; A, t = P[:2].T, P[2]
    res = np.hypot(*(a[ok] @ A.T + t - b[j[ok]]).T)
    # WCSの更新: 新画素 = A*旧画素 + t (0始まり)
    w = WCS(rh); wh = w.to_header(relax=True)
    h = nh.copy()
    for k in list(rh.keys()):
        if k.startswith(("CTYPE", "CRVAL", "CRPIX", "CUNIT", "CD1_", "CD2_", "LONPOLE", "LATPOLE", "EQUINOX", "A_", "B_", "AP_", "BP_")) or k == "WCSAXES":
            h[k] = rh[k]
    for k in ("CDELT1", "CDELT2", "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CROTA1", "CROTA2"):
        if k in h and k not in rh: del h[k]
    crp = A @ (np.array([rh["CRPIX1"], rh["CRPIX2"]]) - 1) + t + 1
    cd = np.array([[rh["CD1_1"], rh["CD1_2"]], [rh["CD2_1"], rh["CD2_2"]]]) @ np.linalg.inv(A)
    h["CRPIX1"], h["CRPIX2"] = crp
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = cd.ravel()
    h["HISTORY"] = "WCS transferred from " + Path(ref).name[:40]
    out = f"{odir}/20260911-{name}.fits"
    fits.writeto(out, fits.getdata(f"{sdir}/{name}.fit"), h, overwrite=True)
    # 検証
    g = Table.read(gaia, format="csv"); m = np.asarray(g["phot_g_mean_mag"], float)
    x, y = WCS(fits.getheader(out)).all_world2pix(np.asarray(g["ra"], float), np.asarray(g["dec"], float), 0)
    nn = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)[0][:, 1]
    ny, nx = nd.shape
    q = (m > 10.5) & (m < 14.5) & (nn > 6) & (x > 25) & (x < nx - 25) & (y > 25) & (y < ny - 25)
    xf, yf = centroid_sources(nd - np.median(nd), x[q], y[q], box_size=9, centroid_func=centroid_com)
    dx, dy = xf - x[q], yf - y[q]
    r = np.hypot(dx - np.nanmedian(dx), dy - np.nanmedian(dy))
    c = np.hypot(x[q] - nx / 2, y[q] - ny / 2) > 600
    th = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    return (f"{name:16s} 移動=({t[0]:+.2f},{t[1]:+.2f})px 回転={th:+.4f}° 票={votes} 対応星={ok.sum()} 残差中央値={np.median(res):.3f}px | "
            f"Gaia {q.sum()}星 ずれ=({np.nanmedian(dx):+.2f},{np.nanmedian(dy):+.2f}) 散らばり中央値={np.nanmedian(r):.2f}px 周辺={np.nanmedian(r[c]):.2f}px "
            f"| {[h.get(k) for k in ('EXPTIME','GAIN','STACKCNT','EGAINSAV','ADCBITS')]}")

if __name__ == "__main__":
    ref, gaia, sdir, odir = sys.argv[1:5]
    with ProcessPoolExecutor(3) as ex:
        for line in ex.map(solve, [(n, ref, gaia, sdir, odir) for n in sys.argv[5:]]): print(line, flush=True)
