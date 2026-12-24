"""
4章（測光設計）・5章（実効ゲイン較正）の動作確認・診断用スクリプト。

data/solved/ 以下のFITSファイルを対象に、
  1. 入力検証（1章）
  2. Gaiaカタログ取得（3章、outputs/にCSVが既にあれば再利用してクエリを省略）
  3. 背景推定（4.2節、Background2D + 局所annulus）
  4. 孤立星選定（4.1/4.3/8章で統一：aperture半径の2倍以上の分離）
  5. Centroidオフセット推定（4.3節）
  6. FWHM実測
  7. 実効ゲイン較正（5章、フラックス vs 分散、正規化基準を仮定しない経験的決定）
  8. Aperture半径のcurve-of-growth / S/N-vs-半径診断（4.1節、較正済みゲイン使用）
を行う。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parent))

from catalog import fetch_gaia_catalog
from edge_calibration import binned_distance_stats, fit_position_correction, measure_ellipticity
from gain_calibration import calibrate_effective_gain, measure_aperture_flux
from photometry import (
    build_star_mask,
    compute_adaptive_local_background,
    estimate_centroid_offset,
    measure_fwhm,
    select_isolated_stars,
    sn_vs_radius,
    subtract_global_background,
)
from validation import validate_fits_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOLVED_DIR = PROJECT_ROOT / "data" / "solved"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# 4.1節：確定済みaperture半径（2026-09-20、実データ検証済み）。
# curve-of-growth診断（半径1.0〜10.0px）でピークが2.5〜3.0pxにあり、
# この視野の極端な混雑度のもとでは孤立星前提の一般的な目安（5〜6px）より
# 小さい半径が最適という結果に基づく。
APERTURE_RADIUS_PX = 3.0

# 5章：暫定採用する実効ゲイン。星間分散法・サブフレームPTC法のいずれも
# この視野の極端な混雑度により収束しなかったため（実装進捗ログ参照）、
# ヘッダーのEGAINSAV（メーカー/ドライバー提供値、電子/ADU@保存ビット深度）と
# raw⇔stacked間フラックス換算係数K（実測値）を組み合わせた値を採用する。
# = EGAINSAV(0.00912) × K(65215.200, src/run_stage2b_ptc.py 2026-09-20実行)
# ユーザー承認済み（2026-09-20）。次回晴天時の低密度視野での検証観測により
# 見直す予定（5章参照）。
ADOPTED_EFFECTIVE_GAIN = 594.7626 * 15  # 1枚分の換算 × STACKCNT（2026-12-24修正）
ISOLATION_FACTOR = 2.0


def filter_unsaturated(data: np.ndarray, x: np.ndarray, y: np.ndarray, idx: np.ndarray,
                        peak_threshold: float = 0.95, half_box: int = 3) -> np.ndarray:
    """
    飽和星（中心付近のピーク値がpeak_threshold超）を除外する。
    ゲイン較正・centroid推定など、実効ゲイン較正に使う孤立星サブセットは
    飽和星が1個混入するだけでフラックスvs分散の関係が大きく歪むため、
    このフィルタは孤立星選定の直後、他の処理より先に適用する。
    """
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


def load_or_fetch_catalog(header, out_dir: Path) -> Table:
    csv_path = out_dir / "gaia_catalog_raw.csv"
    if csv_path.exists():
        print(f"  既存カタログCSVを再利用: {csv_path.relative_to(PROJECT_ROOT)}")
        return Table.read(csv_path, format="csv")
    table, _ = fetch_gaia_catalog(header, mag_limit=19.0)
    table.write(csv_path, format="csv", overwrite=True)
    return table


def main():
    fits_files = sorted(SOLVED_DIR.glob("*.fits"))
    if not fits_files:
        print(f"data/solved/ にFITSファイルが見つかりません: {SOLVED_DIR}")
        return

    for fits_path in fits_files:
        print("=" * 70)
        print(f"対象ファイル: {fits_path.name}")
        print("=" * 70)

        out_dir = OUTPUTS_DIR / fits_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        # --- 1章: 入力検証 ---
        result = validate_fits_input(str(fits_path))
        if not result.passed:
            print("  1章の必須チェックで不合格のためスキップ:")
            for e in result.errors:
                print(f"     - {e}")
            continue
        for w in result.warnings:
            print(f"  [1章 警告] {w}")

        header = result.header
        with fits.open(fits_path) as hdul:
            data = hdul[0].data.astype(np.float64)

        # --- 3章: カタログ（既存CSVがあれば再利用） ---
        print("\n[3章] Gaia DR3カタログ")
        gaia_table = load_or_fetch_catalog(header, out_dir)
        print(f"  カタログ件数: {len(gaia_table)}")

        # --- WCSでカタログ座標→画像座標（背景マスク作成のため先に計算） ---
        wcs = WCS(header)
        ra = np.asarray(gaia_table["ra"], dtype=np.float64)
        dec = np.asarray(gaia_table["dec"], dtype=np.float64)
        gmag = np.asarray(gaia_table["phot_g_mean_mag"], dtype=np.float64)
        x_pred, y_pred = wcs.all_world2pix(ra, dec, 0)

        ny, nx = data.shape

        # --- 4.2節: 背景推定（大域勾配モデル、検出済み星をマスクして計算） ---
        print("\n[4.2節] 背景推定（Background2D、大域勾配モデル、星をマスク）")
        # マスク半径はFWHM実測前のため仕様書記載の目安値(3.7px)の3倍を暫定使用
        star_mask = build_star_mask((ny, nx), x_pred, y_pred, radius=3.0 * 3.7)
        print(f"  マスクした画素の割合: {star_mask.mean()*100:.1f}%"
              f"（この視野の混雑度の高さを反映。極端に高いのは想定通り）")

        bkg_unmasked = subtract_global_background(data)
        bkg_result = subtract_global_background(data, mask=star_mask)
        mask_effect = np.median(bkg_result.background - bkg_unmasked.background)
        print(f"  box_size = {bkg_result.box_size}px, filter_size = {bkg_result.filter_size}")
        print(f"  マスクなし大域モデルとの差（中央値）: {mask_effect:+.5f}"
              f"（背景レベル中央値{np.median(bkg_unmasked.background):.4f}の"
              f"{abs(mask_effect)/np.median(bkg_unmasked.background)*100:.2f}%に相当）")
        print(f"  補正前の大域背景勾配: {bkg_result.gradient_before_pct:.1f}%"
              f"（画面内最大-最小／中央値、仕様書1章の実測値35%との比較用）")
        print(f"  補正後の残留勾配: {bkg_result.gradient_after_pct:.1f}%")

        # --- 孤立星選定（4.1/4.3/8章で統一した基準） ---
        print(f"\n[孤立星選定] 基準：aperture半径×{ISOLATION_FACTOR:.0f}以上の分離"
              f"（確定aperture半径={APERTURE_RADIUS_PX}px → 必要分離="
              f"{ISOLATION_FACTOR*APERTURE_RADIUS_PX:.1f}px）")
        selection = select_isolated_stars(
            x_pred, y_pred, gmag, image_shape=(ny, nx),
            aperture_radius_px=APERTURE_RADIUS_PX,
            isolation_factor=ISOLATION_FACTOR,
            edge_margin_px=40, n_target=150, min_required=15,
        )
        print(f"  画像端を除いた候補数: {selection.n_candidates_in_bounds}")
        print(f"  基準を満たす星: {selection.n_meeting_criterion}個")
        if selection.relaxed:
            print(f"  → 基準を満たす候補が不足していたため緩和。"
                  f"達成した最小分離: {selection.achieved_min_separation_px:.2f}px"
                  f"（本来の必要分離 {selection.required_separation_px:.1f}px を下回る）")
        else:
            print("  → 基準を満たす候補のみを使用（緩和なし）")
        print(f"  最終的に使用する星（明るい順）: {len(selection.idx)}個")

        # 飽和星の除外（ピーク値>=0.95）。centroid・ゲイン較正より前に適用する
        # （飽和星が1個混入するだけでフラックスvs分散の傾きが大きく歪むため）。
        bright_idx = filter_unsaturated(data, x_pred, y_pred, selection.idx)
        n_saturated_removed = len(selection.idx) - len(bright_idx)
        if n_saturated_removed > 0:
            print(f"  飽和星として除外: {n_saturated_removed}個"
                  f"（G={gmag[selection.idx].min():.2f}〜 の明るい星に多い）")
        print(f"  飽和除外後の使用星数: {len(bright_idx)}個")

        if len(bright_idx) < 5:
            print("  候補数が少なすぎるためこのファイルの以降の診断をスキップ")
            continue

        # --- 4.3節: Centroidオフセット推定 ---
        print("\n[4.3節] Centroidオフセット推定（孤立星サブセット）")
        centroid_result = estimate_centroid_offset(
            bkg_result.data_bkgsub, x_pred, y_pred, bright_idx
        )
        print(f"  使用した星数: {centroid_result.n_used}/{centroid_result.n_candidates}")
        print(f"  dx = {centroid_result.dx:+.3f} px (std={centroid_result.dx_std:.3f})")
        print(f"  dy = {centroid_result.dy:+.3f} px (std={centroid_result.dy_std:.3f})")
        print(f"  x位置に対するdxの傾き: {centroid_result.slope_dx_vs_x:.2e} px/px"
              "（回転・スケール残差の兆候チェック用。0に近いほど並進オフセットのみで十分）")
        print(f"  y位置に対するdyの傾き: {centroid_result.slope_dy_vs_y:.2e} px/px")

        # オフセットを全星に一括適用
        x_corr = x_pred + centroid_result.dx
        y_corr = y_pred + centroid_result.dy

        # --- FWHM実測 ---
        print("\n[FWHM実測]（4.1節のaperture半径算出根拠）")
        fwhm_sample_idx = bright_idx[:30]
        fwhms = measure_fwhm(bkg_result.data_bkgsub, x_corr[fwhm_sample_idx], y_corr[fwhm_sample_idx])
        valid_fwhm = fwhms[np.isfinite(fwhms) & (fwhms > 0) & (fwhms < 15)]
        if len(valid_fwhm) >= 3:
            fwhm_median = float(np.median(valid_fwhm))
            fwhm_std = float(np.std(valid_fwhm))
            print(f"  サンプル数: {len(valid_fwhm)}/{len(fwhm_sample_idx)}")
            print(f"  FWHM中央値: {fwhm_median:.2f}px (std={fwhm_std:.2f}px)"
                  "  ※仕様書記載の実測値3.4〜4.0pxとの比較用")
        else:
            fwhm_median = 3.7
            print(f"  有効なFWHM測定が少なかったため、仕様書記載値の中間 {fwhm_median}px を暫定使用")

        r_in = 3.0 * fwhm_median
        r_out = 5.0 * fwhm_median

        # --- 4.2節の診断: 較正用孤立星について、局所annulus推定値が大域モデル
        # （マスク済みBackground2D、data_bkgsub基準では0）と比べて系統的に
        # 超過していないか確認する ---
        print("\n[4.2節 診断] 較正用孤立星の局所annulus vs 大域モデル")
        adaptive = compute_adaptive_local_background(
            bkg_result.data_bkgsub, bkg_result.background_rms,
            x_corr[bright_idx], y_corr[bright_idx],
            np.full(len(bright_idx), r_in), np.full(len(bright_idx), r_out),
        )
        print(f"  局所annulus中央値（大域モデルからの残差）: "
              f"median={np.median(adaptive.local_median):+.5f}, "
              f"mean={np.mean(adaptive.local_median):+.5f}")
        print(f"  局所annulusが正（大域モデルより明るい）の星の割合: "
              f"{np.mean(adaptive.local_median > 0)*100:.1f}%")
        print(f"  乖離が閾値内（局所annulusをそのまま採用）: "
              f"{np.mean(adaptive.used_local)*100:.1f}%")
        print(f"  乖離が閾値超（大域モデルを採用、局所補正を破棄）: "
              f"{np.mean(~adaptive.used_local)*100:.1f}%")

        # --- 5章: 実効ゲイン較正 ---
        # 星間分散法・サブフレームPTC法はいずれもこの視野の混雑度により収束しな
        # かった（実装進捗ログ参照）。星間分散法は参考情報としてのみ記録し、
        # 実際に使う実効ゲインはEGAINSAV×K（ADOPTED_EFFECTIVE_GAIN）を採用する
        # （ユーザー承認済み、2026-09-20）。
        print("\n[5章 参考] 星間分散法（信頼性低、記録のみ）")
        flux_result = measure_aperture_flux(
            bkg_result.data_bkgsub, x_corr[bright_idx], y_corr[bright_idx],
            aperture_radius_px=APERTURE_RADIUS_PX, r_in=r_in, r_out=r_out,
            background_rms=bkg_result.background_rms,
        )
        gain_result = calibrate_effective_gain(flux_result.s_raw, gmag[bright_idx])
        if gain_result.fit_ok:
            print(f"  実効ゲイン（星間分散法、参考値）: {gain_result.effective_gain_e_per_adu:.6f}")
        else:
            print("  フィットが不安定（傾き非正）")

        print(f"\n[5章] 採用する実効ゲイン: {ADOPTED_EFFECTIVE_GAIN:.4f}"
              " （EGAINSAV×K、ユーザー承認済み暫定値）")
        effective_gain = ADOPTED_EFFECTIVE_GAIN

        # 較正プロット保存
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(gain_result.predicted_flux, gain_result.residuals ** 2,
                   s=8, alpha=0.2, color="gray", label="individual star (residual^2)")
        ax.scatter(gain_result.bin_mean_flux, gain_result.bin_variance,
                   s=50, color="C1", label="binned variance")
        if gain_result.fit_ok:
            xx = np.linspace(0, np.max(gain_result.bin_mean_flux) * 1.1, 50)
            yy = xx / gain_result.effective_gain_e_per_adu + gain_result.read_noise_term
            ax.plot(xx, yy, color="C1", ls="--",
                    label=f"fit: gain={gain_result.effective_gain_e_per_adu:.4f}")
        ax.set_xlabel("Predicted flux (data units)")
        ax.set_ylabel("Variance (data units^2)")
        ax.set_title(f"Flux vs Variance ({fits_path.stem})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        gain_plot_path = out_dir / "gain_calibration.png"
        fig.savefig(gain_plot_path, dpi=150)
        plt.close(fig)
        print(f"  -> 較正プロット保存: {gain_plot_path.relative_to(PROJECT_ROOT)}")

        # --- 4.1節: curve-of-growth / S/N-vs-半径 診断（較正済みゲイン使用） ---
        print("\n[4.1節] Aperture半径診断（S/N vs 半径、curve-of-growth）")

        # bright_idx全体（G中央値~17等）は5章のゲイン較正には適する（傾きを出すには
        # 幅広いフラックス範囲が必要）が、大半がこの15秒露出では検出限界付近の暗い星
        # であるため、aperture半径の最適値を判断するcurve-of-growthには不向き
        # （S/Nがノイズフロアに埋もれ、ピークが不明瞭になる）。
        # そのため、ここではbright_idxの中でも明るい上位のサブセットに絞る。
        order_by_mag = np.argsort(gmag[bright_idx])
        sample_idx = bright_idx[order_by_mag[:30]]

        print(f"  S/N診断に使う星（孤立星のうち明るい上位30個）: {len(sample_idx)}個"
              f"（G={gmag[sample_idx].min():.2f}〜{gmag[sample_idx].max():.2f}）"
              if len(sample_idx) else "  S/N診断に使う星がありません")

        if len(sample_idx) < 5:
            continue

        print(f"  使用する実効ゲイン: {effective_gain:.6f}（5章の較正値）")

        radii_px = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0])
        cog_result = sn_vs_radius(
            bkg_result.data_bkgsub, bkg_result.background_rms,
            x_corr, y_corr, gmag, sample_idx, radii_px,
            effective_gain_e_per_adu=effective_gain,
            fwhm_px=fwhm_median,
        )

        print("  半径(px) : 中央値S/N")
        for r, sn in zip(cog_result.radii_px, cog_result.median_sn):
            print(f"    {r:5.1f} : {sn:8.2f}")

        peak_idx = int(np.nanargmax(cog_result.median_sn))
        peak_radius = cog_result.radii_px[peak_idx]
        print(f"  中央値S/Nが最大になる半径: {peak_radius:.1f}px"
              f"（1.5×FWHM = {1.5*fwhm_median:.1f}px との比較用）")

        # プロット保存
        fig, ax = plt.subplots(figsize=(6, 4))
        for i in range(cog_result.sn_per_star.shape[0]):
            ax.plot(cog_result.radii_px, cog_result.sn_per_star[i], color="gray", alpha=0.15, lw=0.7)
        ax.plot(cog_result.radii_px, cog_result.median_sn, color="C1", lw=2.5, marker="o", label="median S/N")
        ax.axvline(peak_radius, color="C1", ls="--", alpha=0.6, label=f"peak radius={peak_radius:.1f}px")
        ax.axvline(1.5 * fwhm_median, color="C0", ls=":", alpha=0.6, label=f"1.5xFWHM={1.5*fwhm_median:.1f}px")
        ax.set_xlabel("Aperture radius (px)")
        ax.set_ylabel("S/N (calibrated effective gain)")
        ax.set_title(f"S/N vs Aperture radius ({fits_path.stem})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        plot_path = out_dir / "sn_vs_radius.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"  -> 診断プロット保存: {plot_path.relative_to(PROJECT_ROOT)}")

        # --- 8章: 画像端除外の初回校正（4.1節のflux捕捉率位置依存性の続き） ---
        # 空間分布をより広くカバーするため、孤立星選定をn_target大きめで
        # 再実行する（centroid/ゲイン較正用のbright_idxとは別サンプル）。
        print("\n[8章] 画像端除外の初回校正（flux捕捉率・ellipticity vs 中心距離）")
        edge_selection = select_isolated_stars(
            x_pred, y_pred, gmag, image_shape=(ny, nx),
            aperture_radius_px=APERTURE_RADIUS_PX, isolation_factor=ISOLATION_FACTOR,
            edge_margin_px=15, n_target=600, min_required=15,
        )
        edge_idx = filter_unsaturated(data, x_pred, y_pred, edge_selection.idx)
        # 明るすぎる（低S/Nバイアスの逆に、飽和寸前でPSF核が歪みうる）星を避けつつ
        # 十分なS/Nを持つ中庸な明るさの星に絞る
        edge_idx = edge_idx[(gmag[edge_idx] > 10) & (gmag[edge_idx] < 16)]
        print(f"  校正用サンプル数: {len(edge_idx)}個（G=10〜16に限定、空間分布重視）")

        xe, ye = x_corr[edge_idx], y_corr[edge_idx]
        cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
        dist_center = np.hypot(xe - cx, ye - cy)
        print(f"  中心からの距離範囲: {dist_center.min():.0f}〜{dist_center.max():.0f}px"
              f"（画像対角半分={np.hypot(cx, cy):.0f}px）")

        flux_r3 = measure_aperture_flux(
            bkg_result.data_bkgsub, xe, ye,
            aperture_radius_px=3.0, r_in=r_in, r_out=r_out,
            background_rms=bkg_result.background_rms,
        )
        flux_r6 = measure_aperture_flux(
            bkg_result.data_bkgsub, xe, ye,
            aperture_radius_px=6.0, r_in=r_in, r_out=r_out,
            background_rms=bkg_result.background_rms,
        )
        ellipticity, fwhm_per_star = measure_ellipticity(
            bkg_result.data_bkgsub, xe, ye, flux_r6.local_bkg_median, radius=r_out,
        )

        valid = (flux_r6.s_raw > 0) & (flux_r3.s_raw > 0) & np.isfinite(ellipticity)
        ratio = flux_r3.s_raw[valid] / flux_r6.s_raw[valid]
        dist_v = dist_center[valid]
        ellip_v = ellipticity[valid]

        # 1. 距離ビンごとの箱ひげ図相当の統計（なだらかな劣化か急激な悪化か）
        ratio_bins = binned_distance_stats(dist_v, ratio, n_bins=6)
        ellip_bins = binned_distance_stats(dist_v, ellip_v, n_bins=6)
        print("\n  距離ビンごとのflux比(r3/r6)：中央値 [Q1, Q3] (n, 外れ値数)")
        for i in range(len(ratio_bins.bin_centers)):
            print(f"    {ratio_bins.bin_edges[i]:6.0f}-{ratio_bins.bin_edges[i+1]:6.0f}px: "
                  f"{ratio_bins.median[i]:.3f} [{ratio_bins.q1[i]:.3f}, {ratio_bins.q3[i]:.3f}] "
                  f"(n={ratio_bins.n[i]}, outliers={ratio_bins.n_outliers[i]})")
        print("\n  距離ビンごとのellipticity：中央値 [Q1, Q3] (n, 外れ値数)")
        for i in range(len(ellip_bins.bin_centers)):
            print(f"    {ellip_bins.bin_edges[i]:6.0f}-{ellip_bins.bin_edges[i+1]:6.0f}px: "
                  f"{ellip_bins.median[i]:.3f} [{ellip_bins.q1[i]:.3f}, {ellip_bins.q3[i]:.3f}] "
                  f"(n={ellip_bins.n[i]}, outliers={ellip_bins.n_outliers[i]})")

        # 2. 位置補正関数の較正・適用・検証
        correction = fit_position_correction(dist_v, ratio)
        print(f"\n  位置補正フィット: slope={correction.slope:.3e}/px, intercept={correction.intercept:.4f}")

        corrected_flux_r3 = correction.apply(flux_r3.s_raw[valid], dist_v)
        corrected_ratio = corrected_flux_r3 / flux_r6.s_raw[valid]
        slope_after, intercept_after = np.polyfit(dist_v, corrected_ratio, 1)
        print(f"  補正後の残留傾き: {slope_after:.3e}/px"
              f"（補正前 {correction.slope:.3e}/px からの低減率: "
              f"{(1 - abs(slope_after)/abs(correction.slope))*100:.1f}%）")

        # プロット：箱ひげ図風（ビン中央値±IQR）+ 個別点、flux比とellipticity
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        ax = axes[0]
        ax.scatter(dist_v, ratio, s=10, alpha=0.25, color="gray", label="raw")
        ax.errorbar(ratio_bins.bin_centers, ratio_bins.median,
                    yerr=[ratio_bins.median - ratio_bins.q1, ratio_bins.q3 - ratio_bins.median],
                    fmt="o-", color="C1", capsize=3, label="median [Q1,Q3]")
        xx = np.linspace(0, dist_v.max(), 50)
        ax.plot(xx, correction.predicted_ratio(xx), color="C0", ls="--", label="linear fit")
        ax.set_xlabel("Distance from center (px)")
        ax.set_ylabel("Flux ratio r=3/r=6")
        ax.legend(fontsize=7)

        ax = axes[1]
        ax.scatter(dist_v, ellip_v, s=10, alpha=0.25, color="gray", label="raw")
        ax.errorbar(ellip_bins.bin_centers, ellip_bins.median,
                    yerr=[ellip_bins.median - ellip_bins.q1, ellip_bins.q3 - ellip_bins.median],
                    fmt="o-", color="C1", capsize=3, label="median [Q1,Q3]")
        ax.set_xlabel("Distance from center (px)")
        ax.set_ylabel("Ellipticity")
        ax.legend(fontsize=7)

        fig.suptitle(f"Edge calibration ({fits_path.stem})")
        fig.tight_layout()
        edge_plot_path = out_dir / "edge_calibration.png"
        fig.savefig(edge_plot_path, dpi=150)
        plt.close(fig)
        print(f"\n  -> 診断プロット保存: {edge_plot_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
