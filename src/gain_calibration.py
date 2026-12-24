"""
S/N定義式・実効ゲイン較正（設計仕様書 5章）

1章項目7の追記により、ピクセル値の正規化基準（分母が4095か65535か等）は
不明であり、確定に時間をかけない方針とした。そのため本モジュールは、
正規化基準を一切仮定せず、正規化データそのものの上で
「フラックス vs 分散」の関係を実測して実効ゲインを経験的に決定する
（仕様書5章が元々想定していた方法）。

方法：
1. 孤立した基準星（4章で統一した2×aperture半径基準）について、
   aperture測光でフラックス S_raw（背景差引後、data units）を測定する。
2. Gaia Gバンド等級から予測される相対フラックスとの比較で測光ゼロ点を
   決め、各星の残差（実測フラックス − 予測フラックス）を求める。
3. 予測フラックスでビニングし、ビンごとの残差分散を計算する。
4. 分散 vs フラックスが線形（Poisson統計）であると仮定して傾きから
   実効ゲイン(e-/ADU相当、data units換算)を求める：Var = Flux/gain + const
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import SigmaClip
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture

from photometry import compute_adaptive_local_background


# 較正ストアの effective_gain_e_per_unit が「スタック全体の合計電子数」への換算
# であることを示す印。この印がない古い値は「1枚分」の換算（2026-12-24以前）。
GAIN_BASIS_STACK_TOTAL = "stack_total"

NORMALIZATION_ADU = 65535.0  # Sirilの正規化出力の分母（16bit）。実測K=65215とほぼ一致


def total_gain_from_frame_ratio(e_per_adu: float, k_raw_per_stacked: float, stackcnt: int) -> float:
    """
    スタック画像の1単位を、全フレーム合計の電子数に換算する係数。

    k_raw_per_stacked は「1枚あたりの平均フラックス(raw ADU) / スタック画像の
    フラックス」なので、e_per_adu * K は1枚分の電子数にしかならない。S/N式の
    ショットノイズ sqrt(S_e) には実際に集めた合計電子数が必要なため、STACKCNTを
    掛ける。Kを実測しているので、平均・合計どちらのスタックでも同じ式でよい。
    """
    return float(e_per_adu) * float(k_raw_per_stacked) * int(stackcnt)


def header_based_total_gain(header, stackcnt: int) -> float:
    """Kを実測できないときの近似値（平均スタック・16bit正規化を仮定）。"""
    e_per_adu = header.get("EGAINSAV")
    if e_per_adu is None:
        e_per_adu = header["CVF"] / 16.0  # CVFは12bit ADU基準、保存値は16bitシフト
    return total_gain_from_frame_ratio(e_per_adu, NORMALIZATION_ADU, stackcnt)


def stored_gain_to_total(values: dict, stackcnt: int) -> tuple[float, bool]:
    """較正ストアの値を合計電子数の換算にする。戻り値: (実効ゲイン, 1枚分の古い値だったか)"""
    gain = float(values["effective_gain_e_per_unit"])
    if values.get("effective_gain_basis") == GAIN_BASIS_STACK_TOTAL:
        return gain, False
    return gain * int(stackcnt), True


@dataclass
class ApertureFluxResult:
    s_raw: np.ndarray  # 背景差引後のaperture合計（data units）
    local_bkg_median: np.ndarray
    local_bkg_std: np.ndarray
    n_pix: np.ndarray
    n_bkg: np.ndarray


def measure_aperture_flux(
    data_bkgsub: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    aperture_radius_px: float,
    r_in: float,
    r_out: float,
    background_rms: np.ndarray | None = None,
) -> ApertureFluxResult:
    positions = list(zip(x, y))
    aperture = CircularAperture(positions, r=aperture_radius_px)
    annulus = CircularAnnulus(positions, r_in=r_in, r_out=r_out)

    ann_stats = ApertureStats(data_bkgsub, annulus, sigma_clip=SigmaClip(sigma=3.0))

    if background_rms is not None:
        # 4.2節：局所annulusと大域モデルの乖離が大きい星は大域モデル（0）を使う
        adaptive = compute_adaptive_local_background(
            data_bkgsub, background_rms, x, y,
            np.full(len(x), r_in), np.full(len(x), r_out),
        )
        local_bkg = adaptive.adaptive_bkg
    else:
        local_bkg = ann_stats.median

    ap_stats = ApertureStats(data_bkgsub, aperture, local_bkg=local_bkg)

    return ApertureFluxResult(
        s_raw=ap_stats.sum,
        local_bkg_median=ann_stats.median,
        local_bkg_std=ann_stats.std,
        n_pix=ap_stats.sum_aper_area.value,
        n_bkg=ann_stats.sum_aper_area.value,
    )


@dataclass
class GainCalibrationResult:
    effective_gain_e_per_adu: float
    read_noise_term: float
    zero_point: float
    bin_mean_flux: np.ndarray
    bin_variance: np.ndarray
    bin_n: np.ndarray
    n_stars_used: int
    residuals: np.ndarray
    predicted_flux: np.ndarray
    fit_ok: bool


def calibrate_effective_gain(
    s_raw: np.ndarray,
    gmag: np.ndarray,
    n_bins: int = 8,
    min_per_bin: int = 5,
) -> GainCalibrationResult:
    """
    フラックス vs 分散の関係から実効ゲインを較正する。

    - 測光ゼロ点 zp は、S_raw = 10^(-0.4*(G - zp)) を仮定し、
      zp = median(G + 2.5*log10(S_raw)) （孤立星の中央値、外れ値に頑健）で決める。
    - 予測フラックス predicted = 10^(-0.4*(G - zp)) に対する残差
      residual = S_raw - predicted を計算し、predictedで等度数ビニングして
      ビンごとの分散を求める。
    - Var(residual) = predicted_flux / effective_gain + const の線形フィット
      （np.polyfit）から effective_gain = 1/slope を得る。
    """
    valid = np.isfinite(s_raw) & (s_raw > 0) & np.isfinite(gmag)
    s_raw = s_raw[valid]
    gmag = gmag[valid]

    zp = float(np.median(gmag + 2.5 * np.log10(s_raw)))
    predicted = 10 ** (-0.4 * (gmag - zp))
    residuals = s_raw - predicted

    order = np.argsort(predicted)
    predicted_sorted = predicted[order]
    residuals_sorted = residuals[order]

    n = len(predicted_sorted)
    edges = np.linspace(0, n, n_bins + 1).astype(int)

    bin_mean_flux = []
    bin_variance = []
    bin_n = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if hi - lo < min_per_bin:
            continue
        chunk = residuals_sorted[lo:hi]
        flux_chunk = predicted_sorted[lo:hi]
        bin_mean_flux.append(float(np.mean(flux_chunk)))
        bin_variance.append(float(np.var(chunk, ddof=1)))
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

    effective_gain = 1.0 / slope if fit_ok else float("nan")

    return GainCalibrationResult(
        effective_gain_e_per_adu=effective_gain,
        read_noise_term=intercept if fit_ok else float("nan"),
        zero_point=zp,
        bin_mean_flux=bin_mean_flux,
        bin_variance=bin_variance,
        bin_n=bin_n,
        n_stars_used=n,
        residuals=residuals,
        predicted_flux=predicted,
        fit_ok=fit_ok,
    )
