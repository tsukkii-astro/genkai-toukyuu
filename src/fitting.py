"""
7章：フィッティングモデル、6章：限界等級の定義

7.1 主手法：カタログ等級・色指数から予測されるフラックス
    S_e_pred = 10^(-0.4*(m + a*(BP-RP) - m_zp))
    （常に正）と、5章のS/N式が想定する分散モデル
    Var_pred = S_e_pred + n_pix・σ_local,e²・(1 + n_pix/n_bkg) を組み合わせ、
    自由パラメータ m_zp（測光ゼロ点）、a（3章で確定した色項の傾き）、
    σ_local,e（実効背景ノイズ）を、符号付きの実測フラックスS_e_obs
    （背景差引後、電子数換算。負の値も含めて全ての星を使う）に対する
    ガウス近似の負の対数尤度で最尤推定する：

        NLL = sum[ (S_e_obs - S_e_pred)^2 / Var_pred + log(Var_pred) ]

    単純な残差二乗和の最小化（重み付き最小二乗の chi^2 項のみ）は使わない。
    分散モデル自体がフィットパラメータ(σ_local,e)に依存するため、それだけを
    最小化するとσ_local,eを発散させて残差を人為的に0に縮小する退化解に陥る
    ことを実データで確認した（2026-09-24）。log(Var_pred)の正則化項を含む
    NLLを使うことで、この退化を防ぐ（分散の最尤推定の標準形）。

7.2 フォールバック：物理モデルの収束が悪い場合、S/N vs 等級の局所線形フィット。
7.3 ロバスト性：初回フィット後、（正規化済みの）残差をシグマクリップして
    外れ値を除外し再フィットする。

6章：S/N=3, S/N=5に対応する等級を、基準色（フィットに使った星のBP-RP中央値）
    における値として、色項の傾きとセットで報告する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clip
from scipy.optimize import brentq, minimize


def predicted_flux(m: np.ndarray, bp_rp: np.ndarray, m_zp: float, a: float) -> np.ndarray:
    """仕様書7.1節：S_e_pred = 10^(-0.4*(m + a*(BP-RP) - m_zp))。"""
    return 10 ** (-0.4 * (m + a * bp_rp - m_zp))


def predicted_variance(s_e_pred: np.ndarray, sigma_local_e: float, n_pix: float, n_bkg: float) -> np.ndarray:
    return s_e_pred + n_pix * sigma_local_e**2 * (1 + n_pix / n_bkg)


def sn_model(m: np.ndarray, m_zp_eff: float, sigma_local_e: float, n_pix: float, n_bkg: float) -> np.ndarray:
    """
    基準色における（色項がゼロになる）S/Nモデル。m_zp_effは基準色まで色項を
    織り込んだ実効ゼロ点（m_zp_eff = m_zp - a*color_ref）。プロット・限界等級
    算出用。
    """
    s_e_pred = 10 ** (-0.4 * (m - m_zp_eff))
    return s_e_pred / np.sqrt(predicted_variance(s_e_pred, sigma_local_e, n_pix, n_bkg))


def _whitened_residual(params, mag, bp_rp, s_e_obs, n_pix, n_bkg):
    m_zp, a, sigma_local_e = params
    s_e_pred = predicted_flux(mag, bp_rp, m_zp, a)
    var_pred = predicted_variance(s_e_pred, sigma_local_e, n_pix, n_bkg)
    return (s_e_obs - s_e_pred) / np.sqrt(var_pred)


def _negative_log_likelihood(params, mag, bp_rp, s_e_obs, n_pix, n_bkg):
    m_zp, a, sigma_local_e = params
    s_e_pred = predicted_flux(mag, bp_rp, m_zp, a)
    var_pred = predicted_variance(s_e_pred, sigma_local_e, n_pix, n_bkg)
    return float(np.sum((s_e_obs - s_e_pred) ** 2 / var_pred + np.log(var_pred)))


def _numerical_param_errors(nll_func, popt, args, eps=1e-4):
    """NLLの2階数値微分（ヘシアン）から漸近的なパラメータ誤差・共分散を推定する。"""
    n_params = len(popt)
    hessian = np.zeros((n_params, n_params))
    for i in range(n_params):
        for j in range(n_params):
            step_i = np.zeros(n_params)
            step_j = np.zeros(n_params)
            step_i[i] = eps * max(abs(popt[i]), 1.0)
            step_j[j] = eps * max(abs(popt[j]), 1.0)
            f_pp = nll_func(popt + step_i + step_j, *args)
            f_pm = nll_func(popt + step_i - step_j, *args)
            f_mp = nll_func(popt - step_i + step_j, *args)
            f_mm = nll_func(popt - step_i - step_j, *args)
            hessian[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * step_i[i] * step_j[j])
    # NLL = 0.5 * (-2 log L) の定義なので、ヘシアンの逆行列がそのまま共分散
    cov = np.linalg.inv(0.5 * hessian)
    return np.sqrt(np.diag(cov)), cov


@dataclass
class FitResult:
    m_zp: float
    m_zp_err: float
    a: float
    a_err: float
    sigma_local_e: float
    sigma_local_e_err: float
    color_ref: float
    m_zp_eff: float  # 基準色での実効ゼロ点 = m_zp - a*color_ref
    m_zp_eff_err: float
    n_pix: float
    n_bkg: float
    n_iterations: int
    n_used_final: int
    n_total: int
    mag_used: np.ndarray
    bp_rp_used: np.ndarray
    s_e_used: np.ndarray
    used_index: np.ndarray
    residuals: np.ndarray
    reduced_chi2: float
    fallback_used: bool = False
    fallback_slope: float | None = None


def fit_sn_vs_magnitude(
    mag: np.ndarray,
    bp_rp: np.ndarray,
    s_e_obs: np.ndarray,
    n_pix: float,
    n_bkg: float,
    m_zp_guess: float,
    sigma_local_e_guess: float,
    a_guess: float = 0.0,
    n_sigma_clip: float = 3.0,
    n_iterations: int = 20,  # 外れ値除去の上限回数。除去する星がなくなれば終了
) -> FitResult:
    """
    仕様書7.1節の物理モデルフィット（色項aを含む3パラメータの最尤推定）
    + 7.3節のロバスト性（正規化残差のシグマクリップ再フィット）。
    """
    valid = np.isfinite(mag) & np.isfinite(bp_rp) & np.isfinite(s_e_obs)
    valid_index = np.where(valid)[0]
    mag_fit = mag[valid]
    color_fit = bp_rp[valid]
    flux_fit = s_e_obs[valid]
    idx_fit = valid_index.copy()
    n_total = len(mag_fit)

    guess = np.array([m_zp_guess, a_guess, sigma_local_e_guess], dtype=float)
    popt = guess
    fallback_used = False
    fallback_slope = None

    for iteration in range(n_iterations + 1):
        # 外れ値が残る間は局所解（ゼロ点が0になる等）に落ちることがあるため、
        # 直前の解と、最初の推定値（ノイズだけ変える）を出発点にして、最も尤度の
        # 高いものを選ぶ
        starts = [popt] + [guess * np.array([1.0, 1.0, k]) for k in (1.0, 3.0, 10.0, 30.0)]
        results = [
            minimize(
                _negative_log_likelihood, start,
                args=(mag_fit, color_fit, flux_fit, n_pix, n_bkg),
                method="L-BFGS-B", bounds=[(0, 50), (-5, 5), (1e-6, None)],
            )
            for start in starts
        ]
        popt = min(results, key=lambda r: r.fun).x
        residuals = _whitened_residual(popt, mag_fit, color_fit, flux_fit, n_pix, n_bkg)

        if iteration < n_iterations:
            clipped = sigma_clip(residuals, sigma=n_sigma_clip, maxiters=1)
            keep = ~clipped.mask
            if np.sum(keep) < 10 or np.sum(~keep) == 0:
                break
            mag_fit = mag_fit[keep]
            color_fit = color_fit[keep]
            flux_fit = flux_fit[keep]
            idx_fit = idx_fit[keep]

    residuals_final = _whitened_residual(popt, mag_fit, color_fit, flux_fit, n_pix, n_bkg)
    reduced_chi2 = float(np.sum(residuals_final**2) / max(len(residuals_final) - 3, 1))

    try:
        perr, pcov = _numerical_param_errors(
            _negative_log_likelihood, popt, (mag_fit, color_fit, flux_fit, n_pix, n_bkg)
        )
    except np.linalg.LinAlgError:
        perr = np.array([np.inf, np.inf, np.inf])
        pcov = np.full((3, 3), np.nan)

    fit_unstable = (not np.all(np.isfinite(perr))) or perr[0] > 5.0
    if fit_unstable:
        fallback_used = True
        s_e_pred = predicted_flux(mag_fit, color_fit, popt[0], popt[1])
        sn_fit = flux_fit / np.sqrt(predicted_variance(s_e_pred, popt[2], n_pix, n_bkg))
        mask_range = (sn_fit > 1) & (sn_fit < 10)
        if np.sum(mask_range) >= 5:
            log_sn = np.log10(np.abs(sn_fit[mask_range]))
            slope, intercept = np.polyfit(mag_fit[mask_range], log_sn, 1)
            fallback_slope = float(slope)

    # 6章：基準色（フィットに使った星のBP-RP中央値）における実効ゼロ点
    color_ref = float(np.median(color_fit))
    m_zp, a, sigma_local_e = popt
    m_zp_eff = m_zp - a * color_ref
    # m_zp_eff = m_zp - a*color_ref の誤差伝播（共分散行列を使う）
    if np.all(np.isfinite(pcov)):
        jac_eff = np.array([1.0, -color_ref, 0.0])
        m_zp_eff_err = float(np.sqrt(jac_eff @ pcov @ jac_eff))
    else:
        m_zp_eff_err = float("nan")

    return FitResult(
        m_zp=float(m_zp),
        m_zp_err=float(perr[0]) if np.isfinite(perr[0]) else float("nan"),
        a=float(a),
        a_err=float(perr[1]) if np.isfinite(perr[1]) else float("nan"),
        sigma_local_e=float(sigma_local_e),
        sigma_local_e_err=float(perr[2]) if np.isfinite(perr[2]) else float("nan"),
        color_ref=color_ref,
        m_zp_eff=m_zp_eff,
        m_zp_eff_err=m_zp_eff_err,
        n_pix=n_pix,
        n_bkg=n_bkg,
        n_iterations=iteration,
        n_used_final=len(mag_fit),
        n_total=n_total,
        mag_used=mag_fit,
        bp_rp_used=color_fit,
        s_e_used=flux_fit,
        used_index=idx_fit,
        residuals=residuals_final,
        reduced_chi2=reduced_chi2,
        fallback_used=fallback_used,
        fallback_slope=fallback_slope,
    )


def find_limiting_magnitude(fit: FitResult, target_sn: float, search_range=(5.0, 30.0)) -> float:
    """基準色における、フィット済みモデルでS/N=target_snとなる等級を数値求解する（6章）。"""
    def f(m):
        return sn_model(m, fit.m_zp_eff, fit.sigma_local_e, fit.n_pix, fit.n_bkg) - target_sn

    lo, hi = search_range
    f_lo, f_hi = f(lo), f(hi)
    if f_lo * f_hi > 0:
        for hi_try in (35.0, 40.0):
            f_hi = f(hi_try)
            if f_lo * f_hi <= 0:
                hi = hi_try
                break
        else:
            return float("nan")

    return float(brentq(f, lo, hi))
