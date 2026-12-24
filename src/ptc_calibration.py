"""
5章：より頑健な代替手法（サブフレーム間のPTC: photon transfer curve）による
実効ゲイン較正。

星間（クロスター）フラックスvs分散法（gain_calibration.py）は、この視野の
極端な混雑度のもとで検証した結果、背景推定の問題（4.2節）だけでは説明できない
不安定な較正値を与えた（実行のたびに0.045〜1.54の間で大きく変動）。
そのため仕様書5章が代替として挙げる、スタック前の個別サブフレーム（15枚）を
用いたPTC法を実装する。同一の星について15枚のサブフレーム間でのフラックスの
ばらつきを使うため、星ごとの系統差（色・混雑度）の影響を受けにくい。

注意（実データで確認した座標変換）：
raw個別フレームはROWORDER=TOP-DOWN、Siril出力（stacked/solved）はBOTTOM-UP
（HISTORYに'TOP-DOWN mirror'とあり、Sirilが上下反転して出力している）。
そのため、stacked画像上の(x, y)をraw個別フレームの座標に変換するには
y_raw = (NAXIS2 - 1) - y_stacked の上下反転が必要（実データで輝星の実際の
位置と照合して確認済み）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture
from photutils.centroids import centroid_sources


def stacked_to_raw_y(y_stacked: np.ndarray, naxis2: int) -> np.ndarray:
    """stacked画像のy座標をraw個別フレームのy座標に変換する（上下反転）。"""
    return (naxis2 - 1) - y_stacked


@dataclass
class PTCResult:
    per_star_mean: np.ndarray  # 各星の15フレーム平均フラックス（raw ADU, 16bitシフト値）
    per_star_var: np.ndarray  # 各星の15フレーム分散
    n_frames_used: np.ndarray  # 各星で有効だったフレーム数
    bin_mean_flux: np.ndarray
    bin_variance: np.ndarray
    bin_n: np.ndarray
    gain_raw_e_per_adu: float
    read_noise_term: float
    fit_ok: bool


def measure_flux_across_subframes(
    raw_paths: list[Path],
    x_stacked: np.ndarray,
    y_stacked: np.ndarray,
    naxis2: int,
    aperture_radius_px: float,
    r_in: float,
    r_out: float,
    search_box_size: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    各サブフレームで、星ごとに軽いcentroid再フィット（フレーム間の位置ズレに
    対応するため）を行った上でaperture測光する。
    戻り値: per_star_mean, per_star_var, n_frames_used （各長さ=星の数）
    """
    n_stars = len(x_stacked)
    n_frames = len(raw_paths)
    y_raw_guess = stacked_to_raw_y(y_stacked, naxis2)

    flux_matrix = np.full((n_stars, n_frames), np.nan)

    for f, path in enumerate(raw_paths):
        data = fits.getdata(path).astype(np.float64)

        x_fit, y_fit = centroid_sources(
            data, x_stacked.copy(), y_raw_guess.copy(), box_size=search_box_size
        )
        valid_pos = np.isfinite(x_fit) & np.isfinite(y_fit)
        # フレーム間ドリフトが異常に大きい場合はガイド位置のまま使う
        dx = x_fit - x_stacked
        dy = y_fit - y_raw_guess
        bad_drift = (np.abs(dx) > search_box_size) | (np.abs(dy) > search_box_size)
        x_use = np.where(valid_pos & ~bad_drift, x_fit, x_stacked)
        y_use = np.where(valid_pos & ~bad_drift, y_fit, y_raw_guess)

        positions = list(zip(x_use, y_use))
        aperture = CircularAperture(positions, r=aperture_radius_px)
        annulus = CircularAnnulus(positions, r_in=r_in, r_out=r_out)

        ann_stats = ApertureStats(data, annulus, sigma_clip=SigmaClip(sigma=3.0))
        ap_stats = ApertureStats(data, aperture, local_bkg=ann_stats.median)

        flux_matrix[:, f] = ap_stats.sum

    per_star_mean = np.nanmean(flux_matrix, axis=1)
    per_star_var = np.nanvar(flux_matrix, axis=1, ddof=1)
    n_frames_used = np.sum(np.isfinite(flux_matrix), axis=1)

    return per_star_mean, per_star_var, n_frames_used


def calibrate_gain_ptc(
    per_star_mean: np.ndarray,
    per_star_var: np.ndarray,
    n_frames_used: np.ndarray,
    n_bins: int = 6,
    min_per_bin: int = 5,
    min_frames: int = 10,
) -> PTCResult:
    """フラックス(mean) vs 分散(var)の関係から、傾き=1/gainで実効ゲインを求める。"""
    valid = (n_frames_used >= min_frames) & np.isfinite(per_star_mean) & np.isfinite(per_star_var)
    mean_flux = per_star_mean[valid]
    var_flux = per_star_var[valid]

    order = np.argsort(mean_flux)
    mean_sorted = mean_flux[order]
    var_sorted = var_flux[order]

    n = len(mean_sorted)
    edges = np.linspace(0, n, n_bins + 1).astype(int)

    bin_mean_flux, bin_variance, bin_n = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if hi - lo < min_per_bin:
            continue
        bin_mean_flux.append(float(np.mean(mean_sorted[lo:hi])))
        bin_variance.append(float(np.mean(var_sorted[lo:hi])))
        bin_n.append(hi - lo)

    bin_mean_flux = np.array(bin_mean_flux)
    bin_variance = np.array(bin_variance)
    bin_n = np.array(bin_n)

    fit_ok = len(bin_mean_flux) >= 3
    if fit_ok:
        slope, intercept = np.polyfit(bin_mean_flux, bin_variance, 1)
        fit_ok = slope > 0
    else:
        slope, intercept = np.nan, np.nan

    gain_raw = 1.0 / slope if fit_ok else float("nan")

    return PTCResult(
        per_star_mean=per_star_mean,
        per_star_var=per_star_var,
        n_frames_used=n_frames_used,
        bin_mean_flux=bin_mean_flux,
        bin_variance=bin_variance,
        bin_n=bin_n,
        gain_raw_e_per_adu=gain_raw,
        read_noise_term=intercept if fit_ok else float("nan"),
        fit_ok=fit_ok,
    )
