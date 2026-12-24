"""測光の円の半径を変えたとき、S/Nと限界等級がどう変わるかを「同じ星」で比べる。

自動の半径(auto)と固定3.0px(fix3)の結果は、そのままでは使った星が違う
(円が小さいほど「近くに別の星がある」として除かれる星が減る)。ここでは
autoとfix3の両方でフラグのない星だけを使い、全部の半径を同じ星で測る。

  1. 実測S/N   … 同じ条件の繰り返し撮影で、同じ星の値がどれだけばらつくか
  2. 限界等級  … 同じ星だけでフィットしたS/N=5, S/N=3の等級
  3. 半径の選び方 … 星を半分に分け、片方で決めた半径を、もう片方で確かめる

入力は run_multi_condition.py の出力(auto, fix3)と位置情報つき画像。読むだけ。
使い方: python tools/compare_aperture.py --solved data/solved/20260911_9sets --run outputs/20260911_4cond
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

RADII = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0])
FIT_RADII = (2.0, 2.5, 3.0)
FIXED = 3.0
MAG_BINS = ((14, 15), (15, 16), (16, 17))
MAIN_BIN = (15, 16)
FLAGS = ("blend_flag", "saturated_flag", "non_point_source_flag", "hot_pixel_flag")


def as_bool(col):
    return np.array([str(v) == "True" for v in col])


def clean(t):
    ok = as_bool(t["in_image"])
    for f in FLAGS:
        ok &= ~as_bool(t[f])
    return ok


def measure(job):
    """1セット分。全部の半径で、同じ星・同じ背景の輪を使って測る。"""
    name, solved, run = job
    from astropy.io import fits
    from astropy.stats import SigmaClip
    from astropy.table import Table
    from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture

    from edge_calibration import fit_position_correction
    from fitting import find_limiting_magnitude, fit_sn_vs_magnitude
    from photometry import build_star_mask, compute_adaptive_local_background, subtract_global_background

    tab = {m: Table.read(run / m / name / "stars.csv", format="csv") for m in ("auto", "fix3")}
    cal = {m: json.loads((run / m / name / "calibration_candidate.json").read_text(encoding="utf-8"))["values"]
           for m in tab}
    t = tab["fix3"]
    if not np.array_equal(t["source_id"], tab["auto"]["source_id"]):
        raise ValueError(f"{name}: autoとfix3で星の並びが違います")
    ok = clean(t) & clean(tab["auto"])

    data = fits.getdata(solved / f"{name}.fits").astype(float)
    ny, nx = data.shape
    x_all, y_all = np.asarray(t["x"], float), np.asarray(t["y"], float)
    mask = build_star_mask(data.shape, x_all, y_all, radius=3.0 * 3.7)
    bkg = subtract_global_background(data, mask=mask)

    x, y = x_all[ok], y_all[ok]
    gmag = np.asarray(t["gmag"], float)[ok]
    color = (np.asarray(t["bp_mag"], float) - np.asarray(t["rp_mag"], float))[ok]
    fwhm, gain = cal["fix3"]["fwhm_reference_px"], cal["fix3"]["effective_gain_e_per_unit"]
    r_in, r_out = 3 * fwhm, 5 * fwhm
    n_bkg = np.pi * (r_out**2 - r_in**2)
    pos = np.column_stack([x, y])
    local = compute_adaptive_local_background(
        bkg.data_bkgsub, bkg.background_rms, x, y, np.full(len(x), r_in), np.full(len(x), r_out)).adaptive_bkg
    sigma = ApertureStats(bkg.data_bkgsub, CircularAnnulus(pos, r_in, r_out),
                          sigma_clip=SigmaClip(sigma=3.0)).std * gain
    dist = np.hypot(x - (nx - 1) / 2, y - (ny - 1) / 2)

    def flux(r):
        ap = CircularAperture(pos, r)
        area = ap.do_photometry(np.ones_like(data))[0]
        return ap.do_photometry(bkg.data_bkgsub)[0] - local * area

    raw = {r: flux(r) for r in sorted({*RADII, *(2 * r for r in FIT_RADII)})}
    s_e = np.array([raw[r] for r in RADII]) * gain
    n_pix = np.pi * RADII[:, None] ** 2
    sn = s_e / np.sqrt(np.abs(s_e) + n_pix * sigma**2 * (1 + n_pix / n_bkg))

    limits = {}
    for r in FIT_RADII:
        edge = (gmag > 10) & (gmag < 16) & (raw[r] > 0) & (raw[2 * r] > 0)
        f = fit_position_correction(dist[edge], raw[r][edge] / raw[2 * r][edge]).apply(raw[r], dist) * gain
        bright = (f > 0) & (gmag < 15)
        zp = float(np.median(gmag[bright] + 2.5 * np.log10(f[bright])))
        fit = fit_sn_vs_magnitude(gmag, color, f, np.pi * r**2, n_bkg, zp, float(np.nanmedian(sigma)))
        limits[r] = (find_limiting_magnitude(fit, 5.0), find_limiting_magnitude(fit, 3.0), fit.n_used_final, fit.n_total)

    # 検算: 3.0pxの値が、もとの測定(stars.csv)と一致するか
    old = np.asarray(t["s_raw"], float)[ok]
    diff = float(np.nanmedian(np.abs(raw[FIXED] - old) / np.abs(old)))
    return {"name": name, "id": np.asarray(t["source_id"])[ok], "gmag": gmag, "s_e": s_e, "sn": sn,
            "limits": limits, "auto_r": cal["auto"]["aperture_radius_px"], "diff": diff}


def repeat_sn(group, pick=None):
    """同じ条件の繰り返しから、星ごとの平均とばらつきを出す。戻り値: 等級, 平均, 分散(半径×星)"""
    ids = group[0]["id"]
    for g in group[1:]:
        ids = np.intersect1d(ids, g["id"])
    if pick is not None:
        ids = ids[pick(ids)]
    idx = [np.array([{v: i for i, v in enumerate(g["id"])}[k] for k in ids]) for g in group]
    gmag = group[0]["gmag"][idx[0]]
    f = np.array([g["s_e"][:, i] for g, i in zip(group, idx)])  # 回 × 半径 × 星
    ref = (gmag < 14.5) & (f > 0).all(axis=(0, 1))
    mean = f.mean(axis=0)
    scale = np.median(f[:, :, ref] / mean[None][:, :, ref], axis=2)  # 回ごとの明るさの差(雲・換算)を除く
    f = f / scale[:, :, None]
    return gmag, f.mean(axis=0), f.var(axis=0, ddof=1)


def binned_sn(gmag, mean, var, lo, hi, n_rep, weights=None):
    from scipy.stats import chi2
    k = np.where((gmag >= lo) & (gmag < hi))[0]
    if weights is not None:
        k = weights.choice(k, len(k))
    unbias = chi2.ppf(0.5, n_rep - 1) / (n_rep - 1)  # 少ない回数の分散の中央値は小さく出るので直す
    return np.median(mean[:, k], axis=1) / np.sqrt(np.median(var[:, k], axis=1) / unbias), len(k)


def make_figure(curves, sets, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("BIZ UDPGothic", "Yu Gothic", "Hiragino Sans") if f in have][:1] or ["sans-serif"]
    ink, sub, grid, colors = "#191919", "#666666", "#e7e7e7", ("#257de0", "#f47230")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    for (label, sn, err), c in zip(curves, colors):
        ax.fill_between(RADII, err[0], err[1], color=c, alpha=0.10, lw=0)
        ax.plot(RADII, sn, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=label)
    ax.set_title("繰り返し撮影のばらつきから出したS/N(15〜16等)", fontsize=11, color=ink, loc="left")
    ax.set_ylabel("S/N", color=sub)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax = axes[1]
    for i, s in enumerate(sets):
        k = (s["gmag"] >= MAIN_BIN[0]) & (s["gmag"] < MAIN_BIN[1])
        v = np.nanmedian(s["sn"][:, k], axis=1)
        ax.plot(RADII, v / v[RADII == FIXED], color=colors[0], lw=1.6, alpha=0.55,
                label="9/11の各セット" if i == 0 else None)
    ax.set_title("式で計算したS/N(3.0pxを1とした比、15〜16等)", fontsize=11, color=ink, loc="left")
    ax.set_ylabel("3.0pxとの比", color=sub)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in axes:
        ax.axvline(FIXED, color=sub, lw=1.5, ls=(0, (4, 3)), zorder=0)
        ax.set_ylim(0, None)
        ax.text(FIXED + 0.08, ax.get_ylim()[1] * 0.04, "固定3.0px", color=sub, fontsize=9)
        ax.set_xlabel("測光の円の半径(px)", color=sub)
        ax.grid(axis="y", color=grid, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=sub, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solved", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=9)
    a = p.parse_args()
    names = sorted(d.name for d in (a.run / "auto").iterdir() if d.is_dir())
    with ProcessPoolExecutor(a.jobs) as ex:
        sets = list(ex.map(measure, [(n, a.solved, a.run) for n in names]))
    out = a.run / "compare_aperture"
    out.mkdir(exist_ok=True)

    print("検算: 3.0pxの値と、もとの測定との差(中央値) 最大", f"{max(s['diff'] for s in sets):.2e}")
    rows, curves = [], []
    rng = np.random.default_rng(0)
    for cond, label in (("-1000ms-450-2", "1000ms G450"), ("-1100ms-450-2", "1100ms G450")):
        group = [s for s in sets if cond in s["name"]]
        n = len(group)
        g, m, v = repeat_sn(group)
        print(f"\n[{label} {n}回] 実測S/N(同じ星)   半径: " + " ".join(f"{r:5.1f}" for r in RADII))
        for lo, hi in MAG_BINS:
            sn, k = binned_sn(g, m, v, lo, hi, n)
            boot = np.array([binned_sn(g, m, v, lo, hi, n, rng)[0] for _ in range(1000)])
            err = np.percentile(boot, [16, 84], axis=0)
            ratio = boot / boot[:, [int(np.where(RADII == FIXED)[0][0])]]
            r_lo, r_hi = np.percentile(ratio, [2.5, 97.5], axis=0)
            i2, i3 = int(np.where(RADII == 2.0)[0][0]), int(np.where(RADII == FIXED)[0][0])
            print(f"  {lo}〜{hi}等 {k:3d}星 " + " " * 14 + " ".join(f"{q:5.2f}" for q in sn)
                  + f"   2.0px/3.0px={sn[i2] / sn[i3]:.2f} (95%: {r_lo[i2]:.2f}〜{r_hi[i2]:.2f})")
            for r, q, e0, e1 in zip(RADII, sn, *err):
                rows.append([label, n, f"{lo}-{hi}", k, r, f"{q:.3f}", f"{e0:.3f}", f"{e1:.3f}"])
            if (lo, hi) == MAIN_BIN:
                curves.append((f"{label}({n}回、{k}星)", sn, err))
        half = {}
        for part in (0, 1):  # 星を番号の偶数・奇数で半分に分ける
            gg, mm, vv = repeat_sn(group, lambda ids, part=part: (ids // 128) % 2 == part)
            half[part] = binned_sn(gg, mm, vv, *MAIN_BIN, n)
        for pick, check in ((0, 1), (1, 0)):
            j = int(np.argmax(half[pick][0]))
            c = half[check][0]
            print(f"  半分({half[pick][1]}星)で決めた半径={RADII[j]:.1f}px → 残り({half[check][1]}星)でのS/Nは3.0pxの{c[j] / c[RADII == FIXED][0]:.2f}倍")

    with open(out / "実測SN_半径別.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["条件", "回数", "等級", "星の数", "半径px", "実測SN", "SN下(68%)", "SN上(68%)"])
        w.writerows(rows)

    print("\n[同じ星だけの限界等級] S/N=5 (S/N=3)")
    with open(out / "限界等級_同じ星.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["セット", "自動の半径px", "半径px", "SN5", "SN3", "使った星", "候補の星"])
        for s in sets:
            print(f"  {s['name']:26s} 自動={s['auto_r']}px  "
                  + "  ".join(f"{r}px: {s['limits'][r][0]:.3f} ({s['limits'][r][1]:.3f}) {s['limits'][r][2]}/{s['limits'][r][3]}星" for r in FIT_RADII))
            for r in FIT_RADII:
                m5, m3, used, total = s["limits"][r]
                w.writerow([s["name"], s["auto_r"], r, f"{m5:.3f}", f"{m3:.3f}", used, total])
    make_figure(curves, sets, out / "半径とSN.png")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
