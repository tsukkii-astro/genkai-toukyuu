"""
8章：品質管理・除外条件のうち、hot pixel・飽和星判定。

- Hot pixel：マスターダークから自前でhot pixelマップを再構築し（Sirilと同基準：
  3σ超）、星の測光位置（aperture範囲内）との近接をチェックする。
  マスターダーク（生の個別フレームと同じROWORDER=TOP-DOWN）と、stacked/solved
  画像（ROWORDER=BOTTOM-UP、Sirilが上下反転して出力）との間には、
  y_raw = (NAXIS2 - 1) - y_stacked の変換が必要（5章のPTC較正で実データにより
  確認済みの変換）。

- 飽和星：単純なピーク値閾値ではなく、PSF中心部の平坦化（flat-top）を
  理論PSF形状（2Dガウシアン）と比較して判定する。まず簡易しきい値
  （ピーク値0.9以上）で候補を絞り込み、候補についてのみ2Dガウシアンフィット
  との比較を行う（全数フィットは計算コストが高いため）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.modeling import fitting, models


def build_master_dark(dark_paths: list[Path]) -> np.ndarray:
    """個別ダークフレームの平均でマスターダークを作る（生のROWORDER=TOP-DOWN基準）。"""
    stack = np.stack([fits.getdata(p).astype(np.float64) for p in dark_paths])
    return np.mean(stack, axis=0)


def find_hot_pixels(master_dark: np.ndarray, sigma_threshold: float = 3.0) -> np.ndarray:
    """マスターダークの中央値+sigma_threshold*MADベース標準偏差を超える画素をhot pixelとする（Sirilと同基準）。"""
    median = np.median(master_dark)
    mad = np.median(np.abs(master_dark - median))
    robust_std = 1.4826 * mad
    threshold = median + sigma_threshold * robust_std
    return master_dark > threshold


def stacked_to_raw_y(y_stacked: np.ndarray, naxis2: int) -> np.ndarray:
    return (naxis2 - 1) - y_stacked


def flag_hot_pixel_proximity(
    hot_pixel_mask: np.ndarray,
    x_stacked: np.ndarray,
    y_stacked: np.ndarray,
    naxis2: int,
    radius: float,
) -> np.ndarray:
    """各星のaperture範囲内（半径radius）にhot pixelが含まれるかを判定する。"""
    ny, nx = hot_pixel_mask.shape
    hot_y, hot_x = np.nonzero(hot_pixel_mask)
    if len(hot_x) == 0:
        return np.zeros(len(x_stacked), dtype=bool)

    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack([hot_x, hot_y]))
    y_raw = stacked_to_raw_y(y_stacked, naxis2)
    query_pts = np.column_stack([x_stacked, y_raw])
    dist, _ = tree.query(query_pts, k=1)
    return dist <= radius


@dataclass
class SaturationCheckResult:
    flat_top_flag: np.ndarray
    peak_ratio: np.ndarray  # 実測ピーク / フィットしたガウシアン振幅（低いほど平坦化）


def assess_saturation_flattop(
    data: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    fwhm_px: float,
    candidate_idx: np.ndarray,
    peak_ratio_threshold: float = 0.85,
) -> SaturationCheckResult:
    """
    候補星（事前に簡易しきい値で絞り込み済み）について、2Dガウシアンフィットを
    行い、実測ピーク値がフィット振幅よりも有意に低い（=中心が理論PSF形状より
    平坦）場合を飽和と判定する。
    """
    n = len(candidate_idx)
    flat_top_flag = np.zeros(n, dtype=bool)
    peak_ratio = np.full(n, np.nan)

    half = max(3, int(round(1.5 * fwhm_px)))
    ny, nx = data.shape
    fitter = fitting.LevMarLSQFitter()

    for i, idx in enumerate(candidate_idx):
        xi, yi = int(round(x[idx])), int(round(y[idx]))
        x0, x1 = max(0, xi - half), min(nx, xi + half + 1)
        y0, y1 = max(0, yi - half), min(ny, yi + half + 1)
        cutout = data[y0:y1, x0:x1]
        if cutout.size < 9:
            continue

        yy, xx = np.mgrid[y0:y1, x0:x1]
        actual_peak = float(np.max(cutout))
        peak_pos = np.unravel_index(np.argmax(cutout), cutout.shape)
        y_peak, x_peak = yy[peak_pos], xx[peak_pos]

        g_init = models.Gaussian2D(
            amplitude=actual_peak, x_mean=x_peak, y_mean=y_peak,
            x_stddev=fwhm_px / 2.355, y_stddev=fwhm_px / 2.355,
        )
        try:
            g_fit = fitter(g_init, xx, yy, cutout, maxiter=200)
        except Exception:
            continue

        fit_amplitude = float(g_fit.amplitude.value)
        if fit_amplitude <= 0:
            continue

        ratio = actual_peak / fit_amplitude
        peak_ratio[i] = ratio
        if ratio < peak_ratio_threshold:
            flat_top_flag[i] = True

    return SaturationCheckResult(flat_top_flag=flat_top_flag, peak_ratio=peak_ratio)
