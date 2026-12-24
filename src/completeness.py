"""
6章：completeness評価（副次指標）。

forced photometryで測光した各星について、ブラインド検出（DAOStarFinder）でも
見つかったかを判定し（9章の恒星一覧CSVのDetection status列）、等級ごとの
検出率（completeness）から50%/90%完全性等級を算出する。

設計方針（2章）通り、S/N-等級の主解析はforced photometryで行い、ブラインド
検出はここでの品質管理・completeness評価にのみ用いる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from photutils.detection import DAOStarFinder
from scipy.spatial import cKDTree


@dataclass
class CompletenessResult:
    detected_blind: np.ndarray  # 各星について、ブラインド検出でも見つかったか
    n_blind_sources: int
    mag_bins: np.ndarray
    completeness: np.ndarray
    mag_50: float
    mag_90: float


def run_blind_detection(data_bkgsub: np.ndarray, background_rms: np.ndarray, fwhm_px: float, n_sigma: float = 3.0):
    """
    DAOStarFinderによるブラインド検出。しきい値は背景RMS中央値のn_sigma倍。
    n_sigma=3.0（ソース検出の一般的な標準値）を既定とする。5.0（forced
    photometryのS/N=5基準と同じ）にすると、50%completenessがS/N=5限界等級と
    一致するのが「独立した検証」ではなく「同じ閾値設計に基づく一致」になって
    しまうため、意図的に異なる基準を用いる（2026-09-25、ユーザー指摘により変更）。
    """
    threshold = n_sigma * float(np.median(background_rms))
    finder = DAOStarFinder(threshold=threshold, fwhm=fwhm_px)
    sources = finder(data_bkgsub)
    return sources


def match_blind_detections(
    x: np.ndarray, y: np.ndarray, sources, match_radius_px: float,
) -> tuple[np.ndarray, int]:
    """forced photometryの各星位置に対し、match_radius_px以内にブラインド検出があるかを判定する。"""
    n = len(x)
    if sources is None or len(sources) == 0:
        return np.zeros(n, dtype=bool), 0

    blind_xy = np.column_stack([sources["xcentroid"], sources["ycentroid"]])
    tree = cKDTree(blind_xy)
    dist, _ = tree.query(np.column_stack([x, y]), k=1)
    detected = dist <= match_radius_px
    return detected, len(sources)


def compute_completeness(
    gmag: np.ndarray, detected_blind: np.ndarray, mag_min: float, mag_max: float, bin_width: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """等級ビンごとの検出率（completeness）を計算する。"""
    edges = np.arange(mag_min, mag_max + bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])
    completeness = np.full(len(centers), np.nan)
    for i in range(len(centers)):
        mask = (gmag >= edges[i]) & (gmag < edges[i + 1])
        if np.sum(mask) >= 5:
            completeness[i] = np.mean(detected_blind[mask])
    return centers, completeness


def find_completeness_magnitude(mag_bins: np.ndarray, completeness: np.ndarray, target: float) -> float:
    """
    completenessがtargetを下回る等級を線形補間で求める。
    明るい方のビンは星数が少なく、統計的なノイズで一時的にtargetを下回る
    ことがあるため（実データで確認済み）、単純に明るい方から最初の交点を
    探すのではなく、暗い方から見て最後にtarget以上だった点を基準に交点を
    求める（=「継続的にtargetを下回る」境界を求める）。
    """
    valid = np.isfinite(completeness)
    mags = mag_bins[valid]
    comp = completeness[valid]
    order = np.argsort(mags)
    mags, comp = mags[order], comp[order]

    above = np.where(comp >= target)[0]
    if len(above) == 0:
        return float("nan")
    idx = above[-1]  # 暗い方から見て最後にtarget以上だったビン
    if idx == len(mags) - 1:
        return float(mags[-1])
    m0, m1 = mags[idx], mags[idx + 1]
    c0, c1 = comp[idx], comp[idx + 1]
    if c0 == c1:
        return float(m1)
    frac = (target - c0) / (c1 - c0)
    return float(m0 + frac * (m1 - m0))


def evaluate_completeness(
    data_bkgsub: np.ndarray,
    background_rms: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    gmag: np.ndarray,
    fwhm_px: float,
    match_radius_px: float | None = None,
) -> CompletenessResult:
    if match_radius_px is None:
        match_radius_px = fwhm_px / 2.0

    sources = run_blind_detection(data_bkgsub, background_rms, fwhm_px)
    detected_blind, n_blind = match_blind_detections(x, y, sources, match_radius_px)

    mag_bins, completeness = compute_completeness(gmag, detected_blind, float(np.min(gmag)), float(np.max(gmag)))
    mag_50 = find_completeness_magnitude(mag_bins, completeness, 0.5)
    mag_90 = find_completeness_magnitude(mag_bins, completeness, 0.9)

    return CompletenessResult(
        detected_blind=detected_blind,
        n_blind_sources=n_blind,
        mag_bins=mag_bins,
        completeness=completeness,
        mag_50=mag_50,
        mag_90=mag_90,
    )
