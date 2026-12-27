"""
全カタログ星に対するforced photometry（4章の確定設計を全星に適用）と、
8章の品質管理フラグ付与。

各星について：
- aperture半径3.0px（確定値）で背景差引後フラックスS_rawを測定
  （背景は4.2節の適応的ローカル/大域モデルを使用）
- 8章で確定した位置補正（画像端でのflux捕捉率低下）をS_rawに適用
- 5章の実効ゲインでS_eに変換し、S/N式（5章）でS/Nを計算
  （位置補正は信号とノイズに同じ倍率で掛かるので、S/Nは補正前の値で計算する）
- 背景ノイズは、星のない場所を同じ測り方で測った実際のばらつきに合わせる（measure_noise_scale）
- 8章の品質フラグ（重星・ブレンド、ruwe、飽和）を付与
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import SigmaClip
from astropy.table import Table
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture
from scipy.spatial import cKDTree

from edge_calibration import PositionCorrection
from photometry import compute_adaptive_local_background


@dataclass
class ForcedPhotometryResult:
    table: Table
    n_pix: float
    n_bkg: float
    noise_scale: float  # 背景ノイズの実測/式（測れないときは1.0）
    n_empty: int  # noise_scaleを測った場所の数


NOISE_SCALE_MIN_POINTS = 200


def measure_noise_scale(
    data_bkgsub: np.ndarray,
    background_rms: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    aperture_radius_px: float,
    fwhm_px: float,
    r_in: float,
    r_out: float,
    n_points: int = 3000,
) -> tuple[float, int]:
    """
    星のない場所での、aperture内合計のばらつきの「実測/式」を返す。

    位置合わせの補間で隣どうしの画素が混ざると、画素1つのばらつきは小さくなるが、
    aperture内の合計のばらつきはあまり減らない。画素のばらつきから計算する5章の式は
    ノイズを小さく見積もるので、その分をここで測る。
    カタログのどの星からも2×FWHM以上離れた場所を使う（2026-12-28、9/11の4回の撮影で、
    くり返しのばらつきから出した値とほぼ同じになることを確認）。
    戻り値: (倍率, 使った場所の数)。場所が足りないときは倍率1.0。
    """
    ny, nx = data_bkgsub.shape
    margin = r_out + 10
    if min(nx, ny) <= 2 * margin:
        return 1.0, 0
    rng = np.random.default_rng(0)
    pts = rng.uniform([margin, margin], [nx - 1 - margin, ny - 1 - margin], (60000, 2))
    star_dist, _ = cKDTree(np.column_stack([x, y])).query(pts)
    pts = pts[star_dist > 2.0 * fwhm_px][:n_points]
    n = len(pts)
    if n < NOISE_SCALE_MIN_POINTS:
        return 1.0, n

    bkg = compute_adaptive_local_background(
        data_bkgsub, background_rms, pts[:, 0], pts[:, 1], np.full(n, r_in), np.full(n, r_out),
    )
    n_pix = np.pi * aperture_radius_px**2
    n_bkg = np.pi * (r_out**2 - r_in**2)
    total = CircularAperture(pts, r=aperture_radius_px).do_photometry(data_bkgsub)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (total - n_pix * bkg.adaptive_bkg) / (bkg.local_std * np.sqrt(n_pix * (1 + n_pix / n_bkg)))
    z = z[np.isfinite(z)]
    if len(z) < NOISE_SCALE_MIN_POINTS:
        return 1.0, len(z)
    return float(1.4826 * np.median(np.abs(z - np.median(z)))), len(z)


def run_forced_photometry(
    data: np.ndarray,
    data_bkgsub: np.ndarray,
    background_rms: np.ndarray,
    gaia_table: Table,
    x: np.ndarray,
    y: np.ndarray,
    aperture_radius_px: float,
    fwhm_px: float,
    effective_gain: float,
    position_correction: PositionCorrection,
    annulus_in_scale: float = 3.0,
    annulus_out_scale: float = 5.0,
    blend_factor: float = 2.0,
    ruwe_threshold: float = 1.4,
    saturation_threshold: float = 0.85,
) -> ForcedPhotometryResult:
    ny, nx = data.shape
    n = len(x)

    r_in = annulus_in_scale * fwhm_px
    r_out = annulus_out_scale * fwhm_px

    in_image = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)

    positions = list(zip(x, y))
    aperture = CircularAperture(positions, r=aperture_radius_px)
    annulus = CircularAnnulus(positions, r_in=r_in, r_out=r_out)

    ann_stats = ApertureStats(data_bkgsub, annulus, sigma_clip=SigmaClip(sigma=3.0))

    adaptive = compute_adaptive_local_background(
        data_bkgsub, background_rms, x, y,
        np.full(n, r_in), np.full(n, r_out),
    )
    local_bkg = adaptive.adaptive_bkg

    ap_stats = ApertureStats(data_bkgsub, aperture, local_bkg=local_bkg)
    n_pix = float(np.nanmedian(ap_stats.sum_aper_area.value))
    n_bkg = float(np.nanmedian(ann_stats.sum_aper_area.value))

    s_raw = ap_stats.sum

    # 8章の画像端校正：画像中心からの距離に基づく位置補正
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    dist_center = np.hypot(x - cx, y - cy)
    s_raw_corrected = position_correction.apply(s_raw, dist_center)

    s_e = s_raw_corrected * effective_gain
    sigma_local_e = ann_stats.std * effective_gain

    noise_scale, n_empty = measure_noise_scale(
        data_bkgsub, background_rms, x, y, aperture_radius_px, fwhm_px, r_in, r_out,
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        # 位置補正はノイズも同じ倍率で増やすので、S/Nは補正の前後で変わらない。
        # 補正後の信号を補正前のノイズで割ると、画像の端ほどS/Nが大きく出てしまう。
        s_e_measured = s_raw * effective_gain
        denom = np.sqrt(np.abs(s_e_measured)
                        + noise_scale**2 * n_pix * sigma_local_e**2 * (1 + n_pix / n_bkg))
        sn = np.where(denom > 0, s_e_measured / denom, np.nan)

    # --- 8章: 品質管理フラグ ---
    # 重星・ブレンド：aperture半径のblend_factor倍以内に別のGaia天体
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    nn_dist, _ = tree.query(pts, k=2)
    nn_dist = nn_dist[:, 1]
    blend_flag = nn_dist < (blend_factor * aperture_radius_px)

    ruwe = np.asarray(gaia_table["ruwe"], dtype=np.float64)
    non_point_source_flag = ruwe > ruwe_threshold

    # ピーク値を測定（8章：飽和星判定はこのピークの高い候補についてのみ、
    # quality_flags.assess_saturation_flattop で理論PSF形状との比較を行う。
    # ここでのpeak_high_flagは、その候補を絞り込むための簡易しきい値に過ぎない）。
    peak = np.full(n, np.nan)
    half_box = 3
    for i in range(n):
        if not in_image[i]:
            continue
        xi, yi = int(round(x[i])), int(round(y[i]))
        cutout = data[max(0, yi - half_box):yi + half_box + 1,
                      max(0, xi - half_box):xi + half_box + 1]
        if cutout.size > 0:
            peak[i] = np.nanmax(cutout)
    peak_high_flag = peak >= saturation_threshold

    table = Table()
    table["source_id"] = gaia_table["source_id"]
    table["x"] = x
    table["y"] = y
    table["ra"] = gaia_table["ra"]
    table["dec"] = gaia_table["dec"]
    table["gmag"] = gaia_table["phot_g_mean_mag"]
    table["bp_mag"] = gaia_table["phot_bp_mean_mag"]
    table["rp_mag"] = gaia_table["phot_rp_mean_mag"]
    table["ruwe"] = ruwe
    table["s_raw"] = s_raw
    table["s_raw_corrected"] = s_raw_corrected
    table["s_e"] = s_e
    table["sigma_local_e"] = sigma_local_e
    table["sn"] = sn
    table["dist_center_px"] = dist_center
    table["in_image"] = in_image
    table["blend_flag"] = blend_flag
    table["non_point_source_flag"] = non_point_source_flag
    table["peak"] = peak
    table["peak_high_flag"] = peak_high_flag

    return ForcedPhotometryResult(table=table, n_pix=n_pix, n_bkg=n_bkg,
                                  noise_scale=noise_scale, n_empty=n_empty)
