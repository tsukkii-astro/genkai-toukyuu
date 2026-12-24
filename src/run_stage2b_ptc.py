"""
5章：サブフレームPTC法による実効ゲイン較正の動作確認スクリプト。

data/raw/20260911-1/lights/ の15枚の個別Lightフレームを使い、
星間分散法（gain_calibration.py）の代替としてPTC法（ptc_calibration.py）で
実効ゲインを較正する。さらに、同じ星についてstacked画像上のフラックスと
raw個別フレームの平均フラックスを比較して換算係数Kを求め、
stacked画像（正規化データ）にそのまま使える実効ゲインを導出する。
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gain_calibration import measure_aperture_flux
from photometry import (
    build_star_mask,
    estimate_centroid_offset,
    measure_fwhm,
    select_isolated_stars,
    subtract_global_background,
)
from ptc_calibration import calibrate_gain_ptc, measure_flux_across_subframes
from validation import validate_fits_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOLVED_DIR = PROJECT_ROOT / "data" / "solved"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RAW_LIGHTS_DIR = PROJECT_ROOT / "data" / "raw" / "20260911-1" / "lights"

BOOTSTRAP_APERTURE_PX = 5.5
ISOLATION_FACTOR = 2.0


def main():
    fits_path = sorted(SOLVED_DIR.glob("*.fits"))[0]
    out_dir = OUTPUTS_DIR / fits_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"対象ファイル: {fits_path.name}")

    result = validate_fits_input(str(fits_path))
    header = result.header
    with fits.open(fits_path) as hdul:
        data = hdul[0].data.astype(np.float64)
    ny, nx = data.shape

    gaia_table = Table.read(out_dir / "gaia_catalog_raw.csv", format="csv")
    wcs = WCS(header)
    ra = np.asarray(gaia_table["ra"], dtype=np.float64)
    dec = np.asarray(gaia_table["dec"], dtype=np.float64)
    gmag = np.asarray(gaia_table["phot_g_mean_mag"], dtype=np.float64)
    x_pred, y_pred = wcs.all_world2pix(ra, dec, 0)

    star_mask = build_star_mask((ny, nx), x_pred, y_pred, radius=3.0 * 3.7)
    bkg_result = subtract_global_background(data, mask=star_mask)

    selection = select_isolated_stars(
        x_pred, y_pred, gmag, image_shape=(ny, nx),
        aperture_radius_px=BOOTSTRAP_APERTURE_PX, isolation_factor=ISOLATION_FACTOR,
        edge_margin_px=40, n_target=150, min_required=15,
    )
    bright_idx = selection.idx
    centroid_result = estimate_centroid_offset(bkg_result.data_bkgsub, x_pred, y_pred, bright_idx)
    x_corr = x_pred + centroid_result.dx
    y_corr = y_pred + centroid_result.dy

    fwhms = measure_fwhm(bkg_result.data_bkgsub, x_corr[bright_idx][:30], y_corr[bright_idx][:30])
    valid_fwhm = fwhms[np.isfinite(fwhms) & (fwhms > 0) & (fwhms < 15)]
    fwhm_median = float(np.median(valid_fwhm)) if len(valid_fwhm) >= 3 else 3.7
    r_in, r_out = 3.0 * fwhm_median, 5.0 * fwhm_median
    print(f"FWHM中央値: {fwhm_median:.2f}px")

    xb, yb = x_corr[bright_idx], y_corr[bright_idx]

    # --- stacked画像上でのフラックス（比較対象） ---
    flux_stacked = measure_aperture_flux(
        bkg_result.data_bkgsub, xb, yb,
        aperture_radius_px=BOOTSTRAP_APERTURE_PX, r_in=r_in, r_out=r_out,
        background_rms=bkg_result.background_rms,
    )

    # --- raw個別サブフレーム15枚でのPTC測光 ---
    raw_paths = sorted(RAW_LIGHTS_DIR.glob("*.fits"))
    print(f"raw個別フレーム数: {len(raw_paths)}")

    per_star_mean, per_star_var, n_frames_used = measure_flux_across_subframes(
        raw_paths, xb, yb, naxis2=ny,
        aperture_radius_px=BOOTSTRAP_APERTURE_PX, r_in=r_in, r_out=r_out,
    )
    print(f"有効フレーム数（星ごと中央値）: {np.median(n_frames_used):.0f}/{len(raw_paths)}")

    ptc_result = calibrate_gain_ptc(per_star_mean, per_star_var, n_frames_used)
    print("\n[PTC法によるゲイン較正]")
    print(f"  ビン数: {len(ptc_result.bin_mean_flux)}")
    for m, v, n in zip(ptc_result.bin_mean_flux, ptc_result.bin_variance, ptc_result.bin_n):
        print(f"    mean_flux={m:10.1f}  variance={v:12.1f}  n={n}")
    if ptc_result.fit_ok:
        print(f"  gain_raw（生ADU、16bitシフト値換算）= {ptc_result.gain_raw_e_per_adu:.6f} e-/ADU")
        egainsav = header.get("EGAINSAV")
        print(f"  比較：ヘッダーEGAINSAV（'Electrons per ADU at saved bit depth'）= {egainsav}")
        cvf = header.get("CVF")
        print(f"  比較：CVF/16（12bit→16bitシフト換算） = {cvf/16:.6f}" if cvf else "")
    else:
        print("  フィット失敗（傾き非正）")

    # --- 換算係数K: raw平均フラックス / stacked正規化フラックス ---
    valid_k = (flux_stacked.s_raw > 0) & (per_star_mean > 0) & np.isfinite(per_star_mean)
    ratios = per_star_mean[valid_k] / flux_stacked.s_raw[valid_k]
    k_median = float(np.median(ratios))
    k_mean = float(np.mean(ratios))
    print(f"\n[換算係数K = raw平均ADU / stacked正規化フラックス]")
    print(f"  n={np.sum(valid_k)}, median={k_median:.3f}, mean={k_mean:.3f}, std={np.std(ratios):.3f}")

    egainsav = header.get("EGAINSAV")
    stackcnt = int(header["STACKCNT"])  # Kは1枚分の換算なので、合計電子数にするため掛ける（2026-12-24修正）
    effective_gain_egainsav = egainsav * k_median * stackcnt
    print(f"\n[stacked画像に使える実効ゲイン: EGAINSAV × K（採用候補）] = "
          f"{egainsav} × {k_median:.3f} × {stackcnt}枚 = {effective_gain_egainsav:.4f} e-/(正規化データ単位)")

    if ptc_result.fit_ok:
        effective_gain_ptc = ptc_result.gain_raw_e_per_adu * k_median * stackcnt
        print(f"[参考: gain_raw(PTCフィット、信頼性低) × K] = "
              f"{effective_gain_ptc:.6f} e-/(正規化データ単位)")

    # 物理的妥当性チェック：G=13等の星の予測フラックスで電子数を試算
    zp_guess = np.median(gmag[bright_idx][valid_k] + 2.5 * np.log10(flux_stacked.s_raw[valid_k]))
    predicted_flux_g13 = 10 ** (-0.4 * (13.0 - zp_guess))
    s_e_g13 = predicted_flux_g13 * effective_gain_egainsav
    print(f"  参考：G=13等の星の推定S_e（EGAINSAV×K使用）≈ {s_e_g13:.1f} electrons"
          "（物理的に数千〜数万電子相当が期待される値との比較用）")

    # プロット
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(per_star_mean, per_star_var, s=10, alpha=0.3, color="gray", label="per-star (15 frames)")
    ax.scatter(ptc_result.bin_mean_flux, ptc_result.bin_variance, s=60, color="C1", label="binned")
    if ptc_result.fit_ok:
        xx = np.linspace(0, np.max(ptc_result.bin_mean_flux) * 1.1, 50)
        yy = xx / ptc_result.gain_raw_e_per_adu + ptc_result.read_noise_term
        ax.plot(xx, yy, color="C1", ls="--", label=f"fit: gain_raw={ptc_result.gain_raw_e_per_adu:.5f}")
    ax.set_xlabel("Mean flux across 15 subframes (raw ADU, 16-bit shifted)")
    ax.set_ylabel("Variance across 15 subframes")
    ax.set_title("PTC: Flux vs Variance (raw subframes)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plot_path = out_dir / "ptc_gain_calibration.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\n-> PTCプロット保存: {plot_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
