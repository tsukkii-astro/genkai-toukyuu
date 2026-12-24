"""
8章：画像端除外の初回校正（設計仕様書 8章、4.1節と連動）

4.1節の診断で、r=3.0px/r=6.0pxのflux捕捉率比が画像中心からの距離に対して
有意に変化する（中心→最遠点で-18.0%、等級換算で約0.21等、S/N=5相当の測光
誤差とほぼ同じ規模）ことが判明した。これは無視できない大きさと判断され、
8章が計画していた「画像端除外の初回校正」をこのデータで行う。

内容：
1. 距離ビンごとのflux比・ellipticityの分布（箱ひげ図相当の統計）を確認し、
   なだらかな劣化か、ある距離から急激に悪化するのかを見る。
2. 既存の線形回帰関係（flux比 vs 距離）を用いて、各星のフラックスを
   画像中心のPSF基準に補正する関数を提供する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import SigmaClip
from photutils.aperture import ApertureStats, CircularAperture


@dataclass
class DistanceBinStats:
    bin_centers: np.ndarray
    bin_edges: np.ndarray
    median: np.ndarray
    q1: np.ndarray
    q3: np.ndarray
    n: np.ndarray
    n_outliers: np.ndarray  # 1.5*IQR外の点数（ビンごと）


def binned_distance_stats(distance: np.ndarray, values: np.ndarray, n_bins: int = 6) -> DistanceBinStats:
    """距離ビンごとの中央値・四分位・外れ値数を計算する（箱ひげ図相当の統計）。"""
    valid = np.isfinite(distance) & np.isfinite(values)
    distance = distance[valid]
    values = values[valid]

    edges = np.linspace(distance.min(), distance.max() * 1.0001, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    median = np.full(n_bins, np.nan)
    q1 = np.full(n_bins, np.nan)
    q3 = np.full(n_bins, np.nan)
    n = np.zeros(n_bins, dtype=int)
    n_outliers = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        mask = (distance >= edges[i]) & (distance < edges[i + 1])
        v = values[mask]
        n[i] = len(v)
        if len(v) == 0:
            continue
        q1[i], median[i], q3[i] = np.percentile(v, [25, 50, 75])
        iqr = q3[i] - q1[i]
        lo, hi = q1[i] - 1.5 * iqr, q3[i] + 1.5 * iqr
        n_outliers[i] = int(np.sum((v < lo) | (v > hi)))

    return DistanceBinStats(
        bin_centers=centers, bin_edges=edges, median=median, q1=q1, q3=q3,
        n=n, n_outliers=n_outliers,
    )


def measure_ellipticity(
    data_bkgsub: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    local_bkg: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    ApertureStatsのモーメントベースのellipticity・fwhmを、星ごとの局所背景を
    差し引いた上で測定する。戻り値: (ellipticity, fwhm)
    """
    positions = list(zip(x, y))
    aperture = CircularAperture(positions, r=radius)
    stats = ApertureStats(data_bkgsub, aperture, local_bkg=local_bkg)
    return np.asarray(stats.ellipticity), np.asarray(stats.fwhm.value if hasattr(stats.fwhm, "value") else stats.fwhm)


@dataclass
class PositionCorrection:
    slope: float
    intercept: float

    def predicted_ratio(self, distance: np.ndarray) -> np.ndarray:
        return self.slope * distance + self.intercept

    def correction_factor(self, distance: np.ndarray) -> np.ndarray:
        """
        画像中心のPSF基準に補正するための係数。
        中心での予測比(intercept)を基準に、距離dでの予測比との比を取る。
        флux_corrected = flux_raw * correction_factor(distance)
        """
        ratio_center = self.intercept
        ratio_at_d = self.predicted_ratio(distance)
        with np.errstate(invalid="ignore", divide="ignore"):
            factor = np.where(ratio_at_d > 0, ratio_center / ratio_at_d, 1.0)
        return factor

    def apply(self, flux: np.ndarray, distance: np.ndarray) -> np.ndarray:
        return flux * self.correction_factor(distance)


def fit_position_correction(distance: np.ndarray, ratio: np.ndarray, n_sigma: float = 3.0) -> PositionCorrection:
    """
    flux比（小半径/大半径）と画像中心からの距離の直線を、外れ値に強い方法で求める。

    近くの星の混入や背景の誤差で比が大きく外れる星があり、単純な最小二乗では
    切片が0.5〜2.0のような物理的にありえない値になった（2026-12-24、9/11の
    9セットで確認）。距離ビンごとの中央値で初期の直線を決め、MADで外れ値を
    除いてから最小二乗で仕上げる。
    """
    distance, ratio = np.asarray(distance, dtype=float), np.asarray(ratio, dtype=float)
    ok = np.isfinite(distance) & np.isfinite(ratio)
    d, r = distance[ok], ratio[ok]
    order = np.argsort(d)
    chunks = np.array_split(order, max(3, min(8, len(d) // 10)))
    bin_d = np.array([np.median(d[c]) for c in chunks])
    bin_r = np.array([np.median(r[c]) for c in chunks])
    slope, intercept = np.polyfit(bin_d, bin_r, 1)
    for _ in range(20):
        res = r - (slope * d + intercept)
        center = np.median(res)
        keep = np.abs(res - center) <= n_sigma * 1.4826 * np.median(np.abs(res - center))
        if keep.sum() < 10:
            break
        new = np.polyfit(d[keep], r[keep], 1)
        done = np.allclose(new, (slope, intercept), rtol=1e-6)
        slope, intercept = new
        if done:
            break
    return PositionCorrection(slope=float(slope), intercept=float(intercept))
