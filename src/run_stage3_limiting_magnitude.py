"""
6章（限界等級の定義）・7章（フィッティングモデル）・9章（出力仕様）の実行スクリプト。

data/solved/ 以下のFITSファイルを対象に、確定済みの4章・5章・8章の設計
（aperture半径3.0px、実効ゲイン594.7626、画像端位置補正）を全カタログ星に
適用してforced photometryを行い、S/N vs 等級の物理モデルフィットから
限界等級（S/N=3, S/N=5）を求める。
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

from catalog import fetch_gaia_catalog
from completeness import evaluate_completeness
from edge_calibration import binned_distance_stats, fit_position_correction, measure_ellipticity
from fitting import fit_sn_vs_magnitude, find_limiting_magnitude, sn_model
from forced_photometry_full import run_forced_photometry
from gain_calibration import measure_aperture_flux
from photometry import (
    build_star_mask,
    estimate_centroid_offset,
    measure_fwhm,
    select_isolated_stars,
    subtract_global_background,
)
from quality_flags import (
    assess_saturation_flattop,
    build_master_dark,
    find_hot_pixels,
    flag_hot_pixel_proximity,
)
from validation import check_calibration_frame_dates, validate_fits_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOLVED_DIR = PROJECT_ROOT / "data" / "solved"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RAW_SESSION_DIR = PROJECT_ROOT / "data" / "raw" / "20260911-1"
DARKS_DIR = RAW_SESSION_DIR / "darks"

APERTURE_RADIUS_PX = 3.0
ISOLATION_FACTOR = 2.0
ADOPTED_EFFECTIVE_GAIN = 594.7626 * 15  # 1枚分の換算 × STACKCNT（2026-12-24修正）


def load_or_fetch_catalog(header, out_dir: Path) -> Table:
    csv_path = out_dir / "gaia_catalog_raw.csv"
    if csv_path.exists():
        return Table.read(csv_path, format="csv")
    table, _ = fetch_gaia_catalog(header, mag_limit=19.0)
    table.write(csv_path, format="csv", overwrite=True)
    return table


def filter_unsaturated(data, x, y, idx, peak_threshold=0.95, half_box=3):
    ny, nx = data.shape
    keep = []
    for i in idx:
        xi, yi = int(round(x[i])), int(round(y[i]))
        if 0 <= yi < ny and 0 <= xi < nx:
            cutout = data[max(0, yi - half_box):yi + half_box + 1,
                          max(0, xi - half_box):xi + half_box + 1]
            if cutout.size > 0 and np.nanmax(cutout) < peak_threshold:
                keep.append(i)
    return np.array(keep, dtype=idx.dtype)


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

    # --- 1章項目3: キャリブレーションフレームの撮影日整合性チェック ---
    print("\n[1章] キャリブレーションフレーム撮影日チェック")
    date_check = check_calibration_frame_dates(
        RAW_SESSION_DIR / "lights", RAW_SESSION_DIR / "darks",
        RAW_SESSION_DIR / "flats", RAW_SESSION_DIR / "biases",
    )
    print(f"  Light DATE-OBS: {date_check.light_date_obs}")
    for label, gap in date_check.time_gaps.items():
        print(f"  {label}とのDATE-OBS差: {gap:+.2f}時間")
    if date_check.requires_confirmation:
        print("  [警告] 暦日が異なるキャリブレーションフレームがあります。"
              "このまま続行してよいか要確認：")
        for m in date_check.mismatches:
            print(f"    - {m}")
    else:
        print("  すべて同一暦日で撮影されています。問題なし。")

    gaia_table = load_or_fetch_catalog(header, out_dir)
    print(f"カタログ件数: {len(gaia_table)}")

    wcs = WCS(header)
    ra = np.asarray(gaia_table["ra"], dtype=np.float64)
    dec = np.asarray(gaia_table["dec"], dtype=np.float64)
    gmag = np.asarray(gaia_table["phot_g_mean_mag"], dtype=np.float64)
    x_pred, y_pred = wcs.all_world2pix(ra, dec, 0)

    # --- 4.2節: 背景推定（マスク付き） ---
    star_mask = build_star_mask((ny, nx), x_pred, y_pred, radius=3.0 * 3.7)
    bkg_result = subtract_global_background(data, mask=star_mask)
    print(f"背景勾配: 補正前{bkg_result.gradient_before_pct:.1f}% -> 補正後{bkg_result.gradient_after_pct:.1f}%")

    # --- 孤立星選定・centroidオフセット ---
    selection = select_isolated_stars(
        x_pred, y_pred, gmag, image_shape=(ny, nx),
        aperture_radius_px=APERTURE_RADIUS_PX, isolation_factor=ISOLATION_FACTOR,
        edge_margin_px=40, n_target=150, min_required=15,
    )
    bright_idx = filter_unsaturated(data, x_pred, y_pred, selection.idx)
    centroid_result = estimate_centroid_offset(bkg_result.data_bkgsub, x_pred, y_pred, bright_idx)
    print(f"Centroidオフセット: dx={centroid_result.dx:+.3f}px, dy={centroid_result.dy:+.3f}px")

    x_corr = x_pred + centroid_result.dx
    y_corr = y_pred + centroid_result.dy

    # --- FWHM実測 ---
    fwhm_sample_idx = bright_idx[:30]
    fwhms = measure_fwhm(bkg_result.data_bkgsub, x_corr[fwhm_sample_idx], y_corr[fwhm_sample_idx])
    valid_fwhm = fwhms[np.isfinite(fwhms) & (fwhms > 0) & (fwhms < 15)]
    fwhm_median = float(np.median(valid_fwhm)) if len(valid_fwhm) >= 3 else 4.05
    print(f"FWHM中央値: {fwhm_median:.2f}px")
    r_in, r_out = 3.0 * fwhm_median, 5.0 * fwhm_median

    # --- 8章: 画像端位置補正の較正 ---
    edge_selection = select_isolated_stars(
        x_pred, y_pred, gmag, image_shape=(ny, nx),
        aperture_radius_px=APERTURE_RADIUS_PX, isolation_factor=ISOLATION_FACTOR,
        edge_margin_px=15, n_target=600, min_required=15,
    )
    edge_idx = filter_unsaturated(data, x_pred, y_pred, edge_selection.idx)
    edge_idx = edge_idx[(gmag[edge_idx] > 10) & (gmag[edge_idx] < 16)]
    xe, ye = x_corr[edge_idx], y_corr[edge_idx]
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    dist_e = np.hypot(xe - cx, ye - cy)
    flux_r3 = measure_aperture_flux(bkg_result.data_bkgsub, xe, ye, APERTURE_RADIUS_PX, r_in, r_out,
                                     background_rms=bkg_result.background_rms)
    flux_r6 = measure_aperture_flux(bkg_result.data_bkgsub, xe, ye, 6.0, r_in, r_out,
                                     background_rms=bkg_result.background_rms)
    valid_e = (flux_r6.s_raw > 0) & (flux_r3.s_raw > 0)
    position_correction = fit_position_correction(dist_e[valid_e], flux_r3.s_raw[valid_e] / flux_r6.s_raw[valid_e])
    print(f"画像端位置補正: slope={position_correction.slope:.3e}/px, intercept={position_correction.intercept:.4f}")

    # --- 4章・5章・8章: 全カタログ星のforced photometry ---
    print(f"\n全カタログ星（{len(gaia_table)}個）に forced photometry を実行中...")
    fp = run_forced_photometry(
        data, bkg_result.data_bkgsub, bkg_result.background_rms, gaia_table,
        x_corr, y_corr, APERTURE_RADIUS_PX, fwhm_median, ADOPTED_EFFECTIVE_GAIN,
        position_correction,
    )
    stars = fp.table
    print(f"n_pix={fp.n_pix:.2f}, n_bkg={fp.n_bkg:.2f}")

    # --- 8章: Hot pixel判定（マスターダークから自前で再構築、3σ超） ---
    print("\n[8章] Hot pixel判定")
    dark_paths = sorted(DARKS_DIR.glob("*.fits"))
    print(f"  マスターダーク: {len(dark_paths)}枚から構築")
    master_dark = build_master_dark(dark_paths)
    hot_pixel_mask = find_hot_pixels(master_dark, sigma_threshold=3.0)
    print(f"  Hot pixel数: {np.sum(hot_pixel_mask)}"
          f"（{np.sum(hot_pixel_mask)/hot_pixel_mask.size*100:.3f}%）")
    hot_pixel_flag = flag_hot_pixel_proximity(
        hot_pixel_mask, x_corr, y_corr, naxis2=ny, radius=APERTURE_RADIUS_PX,
    )
    print(f"  Hot pixelの近接でフラグされた星: {np.sum(hot_pixel_flag)}")

    # --- 8章: 飽和星判定（PSF中心部の平坦化を理論PSF形状と比較） ---
    print("\n[8章] 飽和星判定（flat-top vs 理論PSF形状）")
    candidate_idx = np.where(stars["in_image"] & stars["peak_high_flag"])[0]
    print(f"  簡易しきい値（peak>=0.85）候補: {len(candidate_idx)}個")
    sat_result = assess_saturation_flattop(
        data, x_corr, y_corr, fwhm_median, candidate_idx, peak_ratio_threshold=0.85,
    )
    saturated_flag = np.zeros(len(stars), dtype=bool)
    saturated_flag[candidate_idx] = sat_result.flat_top_flag
    print(f"  flat-top（飽和）と判定された星: {np.sum(saturated_flag)}/{len(candidate_idx)}"
          "（候補のうち理論PSF形状と有意に異なるもの）")

    stars["hot_pixel_flag"] = hot_pixel_flag
    stars["saturated_flag"] = saturated_flag

    clean = (
        stars["in_image"] & (~stars["blend_flag"]) & (~stars["saturated_flag"])
        & (~stars["non_point_source_flag"]) & (~stars["hot_pixel_flag"])
    )
    print(f"\nフィット対象（フラグなし・視野内）: {np.sum(clean)}/{len(stars)}")

    # --- 7章: フィッティング ---
    # 2026-09-24 ユーザー提案により変更：
    #  (1) S/N（log/sqrtの都合でS/N>0のみしか扱えず、限界等級付近で最も重要な
    #      暗い星の一部がtruncationされてしまう）ではなく、符号付きの実測
    #      フラックスS_e（負もありうる）を目的変数とした最尤フィットに変更。
    #  (2) 3章で確定した色依存性（有意、傾き-0.30±0.04, 7.65σ）を、事後補正
    #      ではなくモデル自体に組み込み、m_zp・a（色項）・sigma_local_eを
    #      同時に最尤推定する（src/fitting.py参照）。
    good_zp_sample = clean & (stars["sn"] > 20)
    if np.sum(good_zp_sample) < 5:
        good_zp_sample = clean & (stars["sn"] > 5)
    zp_guess = float(np.median(
        np.asarray(stars["gmag"][good_zp_sample]) + 2.5 * np.log10(np.asarray(stars["s_e"][good_zp_sample]))
    ))
    sigma_guess = float(np.median(np.asarray(stars["sigma_local_e"][clean])))
    print(f"\n初期値: m_zp_guess={zp_guess:.3f}, sigma_local_e_guess={sigma_guess:.3f}, a_guess=0.0")

    mag = np.asarray(stars["gmag"][clean])
    bp_rp_all = np.asarray(stars["bp_mag"][clean]) - np.asarray(stars["rp_mag"][clean])
    s_e_obs = np.asarray(stars["s_e"][clean])
    sn = np.asarray(stars["sn"][clean])  # 表示・参考用（フィットには使わない）
    fit = fit_sn_vs_magnitude(mag, bp_rp_all, s_e_obs, fp.n_pix, fp.n_bkg, zp_guess, sigma_guess)

    print("\n[7章] フィット結果（色項込み、3パラメータ最尤推定）")
    print(f"  m_zp = {fit.m_zp:.4f} +/- {fit.m_zp_err:.4f}")
    print(f"  a（色項の傾き） = {fit.a:.4f} +/- {fit.a_err:.4f}")
    print(f"  sigma_local_e = {fit.sigma_local_e:.4f} +/- {fit.sigma_local_e_err:.4f}")
    print(f"  reduced chi^2 = {fit.reduced_chi2:.3f}（1に近いほどノイズモデルが妥当）")
    print(f"  反復回数: {fit.n_iterations}, 使用星数: {fit.n_used_final}/{fit.n_total}"
          "（truncationなし、全ての有限値を使用）")
    print(f"  フォールバック使用: {fit.fallback_used}")
    if fit.fallback_used:
        print(f"  フォールバック傾き: {fit.fallback_slope}")
    print(f"\n  基準色（フィット星のBP-RP中央値）: {fit.color_ref:.3f}")
    print(f"  基準色での実効ゼロ点 m_zp_eff = m_zp - a*color_ref = {fit.m_zp_eff:.4f} +/- {fit.m_zp_eff_err:.4f}")

    # --- 6章: 限界等級（基準色における値。色項の傾きとセットで報告） ---
    m_sn3 = find_limiting_magnitude(fit, 3.0)
    m_sn5 = find_limiting_magnitude(fit, 5.0)
    print("\n[6章] 限界等級（基準色 BP-RP={:.3f} における値）".format(fit.color_ref))
    print(f"  S/N=5: G = {m_sn5:.3f}")
    print(f"  S/N=3: G = {m_sn3:.3f}")
    print(f"  色項の傾き a = {fit.a:.4f} +/- {fit.a_err:.4f}"
          "（BP-RPが基準色より1等大きい/小さい星は、限界等級がおよそa等浅く/深くなる）")

    # --- 7.4節: 検証プロット ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.scatter(mag, sn, s=4, alpha=0.15, color="gray", label="all (clean)")
    ax.scatter(fit.mag_used, sn[fit.used_index], s=4, alpha=0.3, color="C0", label="used in fit")
    mm = np.linspace(mag.min(), mag.max(), 300)
    ax.plot(mm, sn_model(mm, fit.m_zp_eff, fit.sigma_local_e, fp.n_pix, fp.n_bkg), color="C1", lw=2,
            label=f"fit model (at color_ref={fit.color_ref:.2f})")
    ax.axhline(5, color="green", ls=":", label="S/N=5")
    ax.axhline(3, color="red", ls=":", label="S/N=3")
    ax.axvline(m_sn5, color="green", ls="--", alpha=0.6)
    ax.axvline(m_sn3, color="red", ls="--", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Gaia G magnitude")
    ax.set_ylabel("S/N")
    ax.set_title("S/N vs magnitude")
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    ax.scatter(fit.mag_used, fit.residuals, s=6, alpha=0.3, color="gray")
    ax.axhline(0, color="C1", ls="--")
    ax.axhline(3, color="gray", ls=":", lw=0.7)
    ax.axhline(-3, color="gray", ls=":", lw=0.7)
    ax.set_xlabel("Gaia G magnitude")
    ax.set_ylabel("Whitened residual ((S_e,obs - S_e,pred)/sigma_pred)")
    ax.set_title("Whitened residual vs magnitude")

    # --- 3章: 色依存性の事後検証 ---
    # モデル自体に色項aを組み込んだ後、残差に色依存性が残っていないか確認する
    # （残った場合は線形補正だけでは不十分＝(b)QE曲線ベースの検討が必要になる）。
    from scipy.stats import linregress

    bp_rp_used = fit.bp_rp_used
    color_valid = np.isfinite(bp_rp_used) & np.isfinite(fit.residuals)
    color_reg = linregress(bp_rp_used[color_valid], fit.residuals[color_valid])
    print("\n[3章] 色項導入後の残差 vs BP-RP（事後検証：傾きが0に近ければ補正成功）")
    print(f"  使用星数: {np.sum(color_valid)}")
    print(f"  BP-RP範囲: {bp_rp_used[color_valid].min():.3f} 〜 {bp_rp_used[color_valid].max():.3f}")
    print(f"  残留傾き: {color_reg.slope:.4f} +/- {color_reg.stderr:.4f} (per BP-RP mag)")
    print(f"  p値: {color_reg.pvalue:.4f}, r値: {color_reg.rvalue:.4f}")
    n_sigma_from_zero = abs(color_reg.slope) / color_reg.stderr if color_reg.stderr > 0 else float("nan")
    print(f"  残留傾きがゼロから何σ離れているか: {n_sigma_from_zero:.2f}σ")

    ax = axes[1, 0]
    ax.scatter(bp_rp_used[color_valid], fit.residuals[color_valid], s=6, alpha=0.3, color="gray")
    xx_c = np.linspace(bp_rp_used[color_valid].min(), bp_rp_used[color_valid].max(), 50)
    ax.plot(xx_c, color_reg.slope * xx_c + color_reg.intercept, color="C1", ls="--",
            label=f"residual slope={color_reg.slope:.3f}+/-{color_reg.stderr:.3f} (p={color_reg.pvalue:.3f})")
    ax.axhline(0, color="gray", ls=":")
    ax.set_xlabel("BP - RP")
    ax.set_ylabel("Whitened residual (after color term)")
    ax.set_title("Post-fit residual vs color (verification)")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    ax.hist(fit.residuals, bins=50, color="gray")
    ax.set_xlabel("Whitened residual")
    ax.set_title("Residual histogram")

    fig.suptitle(f"S/N-magnitude fit ({fits_path.stem})")
    fig.tight_layout()
    plot_path = out_dir / "sn_vs_mag.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\n-> プロット保存: {plot_path.relative_to(PROJECT_ROOT)}")

    # --- 6章: completeness評価（副次指標） ---
    # 注：画像範囲外の星（in_image=False）は原理的にブラインド検出されえない
    # ため、completeness計算に含めると全等級ビンで見かけ上の完全性が
    # 不当に下がる。in_image内の星のみを対象にする。
    print("\n[6章] completeness評価（ブラインド検出との照合）")
    in_image_mask = np.asarray(stars["in_image"], dtype=bool)
    comp_result = evaluate_completeness(
        bkg_result.data_bkgsub, bkg_result.background_rms,
        x_corr[in_image_mask], y_corr[in_image_mask],
        np.asarray(stars["gmag"])[in_image_mask], fwhm_median,
    )
    print(f"  ブラインド検出数: {comp_result.n_blind_sources}"
          "（この視野は極端に密集しているため、多くはブレンドした検出になっている可能性が高い）")
    print(f"  completeness 50%: G = {comp_result.mag_50:.3f}")
    print(f"  completeness 90%: G = {comp_result.mag_90:.3f}")
    print("  等級ビンごとのcompleteness:")
    for m, c in zip(comp_result.mag_bins, comp_result.completeness):
        if np.isfinite(c):
            print(f"    G={m:.2f}: {c*100:.1f}%")

    detected_blind_full = np.zeros(len(stars), dtype=bool)
    detected_blind_full[in_image_mask] = comp_result.detected_blind
    stars["detected_blind"] = detected_blind_full

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(comp_result.mag_bins, comp_result.completeness * 100, "o-", color="C0")
    ax.axhline(50, color="gray", ls=":")
    ax.axhline(90, color="gray", ls=":")
    if np.isfinite(comp_result.mag_50):
        ax.axvline(comp_result.mag_50, color="red", ls="--", label=f"50%: G={comp_result.mag_50:.2f}")
    if np.isfinite(comp_result.mag_90):
        ax.axvline(comp_result.mag_90, color="green", ls="--", label=f"90%: G={comp_result.mag_90:.2f}")
    ax.set_xlabel("Gaia G magnitude")
    ax.set_ylabel("Completeness (%)")
    ax.set_title(f"Blind-detection completeness ({fits_path.stem})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    comp_plot_path = out_dir / "completeness.png"
    fig.savefig(comp_plot_path, dpi=150)
    plt.close(fig)
    print(f"  -> プロット保存: {comp_plot_path.relative_to(PROJECT_ROOT)}")

    # --- 9章: 出力 ---
    csv_path = out_dir / "stars.csv"
    stars.write(csv_path, format="csv", overwrite=True)
    print(f"-> 恒星一覧CSV保存: {csv_path.relative_to(PROJECT_ROOT)}")

    summary_path = out_dir / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"対象ファイル: {fits_path.name}\n")
        f.write(f"Exposure: {header.get('EXPTIME')}s x {header.get('STACKCNT')}枚 (Gain={header.get('GAIN')})\n")
        f.write(f"Aperture半径: {APERTURE_RADIUS_PX}px\n")
        f.write(f"実効ゲイン: {ADOPTED_EFFECTIVE_GAIN}\n")
        f.write(f"基準色（BP-RP中央値）: {fit.color_ref:.3f}\n")
        f.write(f"限界等級 S/N=5（基準色）: G={m_sn5:.3f}\n")
        f.write(f"限界等級 S/N=3（基準色）: G={m_sn3:.3f}\n")
        f.write(f"色項の傾き a: {fit.a:.4f}+/-{fit.a_err:.4f} "
                "(BP-RPが基準色より1大きい/小さい星は限界等級がおよそa等浅く/深くなる)\n")
        f.write(f"フィットパラメータ: m_zp={fit.m_zp:.4f}+/-{fit.m_zp_err:.4f}, "
                f"m_zp_eff(基準色)={fit.m_zp_eff:.4f}+/-{fit.m_zp_eff_err:.4f}, "
                f"sigma_local_e={fit.sigma_local_e:.4f}+/-{fit.sigma_local_e_err:.4f}\n")
        f.write(f"reduced chi^2: {fit.reduced_chi2:.3f}\n")
        f.write(f"使用星数: {fit.n_used_final}/{fit.n_total}\n")
        f.write(f"色項導入後の残留色依存性（事後検証）: 傾き={color_reg.slope:.4f}+/-{color_reg.stderr:.4f}, "
                f"p値={color_reg.pvalue:.4f}, BP-RP範囲={bp_rp_used[color_valid].min():.3f}"
                f"〜{bp_rp_used[color_valid].max():.3f}, 使用星数={np.sum(color_valid)}\n")
        f.write(f"Hot pixel近接フラグ: {np.sum(stars['hot_pixel_flag'])}/{len(stars)}\n")
        f.write(f"飽和（flat-top）フラグ: {np.sum(stars['saturated_flag'])}/{len(stars)}\n")
        f.write(f"completeness 50%: G={comp_result.mag_50:.3f}\n")
        f.write(f"completeness 90%: G={comp_result.mag_90:.3f}\n")
        f.write(f"ブラインド検出数: {comp_result.n_blind_sources}\n")
    print(f"-> サマリー保存: {summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
