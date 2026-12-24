"""
測光設計（設計仕様書 4章）

4.1 Aperture半径：最終値は未確定（10章）。本モジュールはcurve-of-growth /
    S/N-vs-半径解析用の関数を提供し、確定は実データ結果をユーザーに提示した上で行う。
4.2 背景推定：2段階方式。
    1. Background2Dによる大域勾配モデルの除去（メッシュサイズも10章で未確定のため、
       仕様書の目安レンジ100〜200pxの中間値150pxを初期値として使用し、診断結果を提示する）
    2. 各星のaperture周囲annulus（内径3xFWHM, 外径5xFWHM）でシグマクリップ中央値を局所推定
4.3 Centroid：明るく孤立した基準星のサブセットで系統的オフセット(dx, dy)を推定し、
    全ての星に一括適用する（暗い星は個別centroid再フィットしない）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.table import Table
from astropy.wcs import WCS
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture
from photutils.background import Background2D, SExtractorBackground
from photutils.centroids import centroid_sources
from photutils.profiles import RadialProfile

# --- 4.2: 背景推定 ---

# Background2Dのメッシュサイズ初期値。仕様書の目安（100〜200px四方、要調整）の
# 中間値。10章の未確定項目のため、最終値はここで得られる勾配診断結果をもとに
# ユーザーに確認する。
DEFAULT_BOX_SIZE = 150
DEFAULT_FILTER_SIZE = 3

# 局所annulusと大域2Dモデルの乖離が「小さい」とみなす閾値（背景RMSの何倍か）。
# 4.2節：乖離がこれ以下なら局所annulusによる仕上げ補正を採用し、
# 超える場合は大域モデルの値をそのまま使う（近傍星によるannulus汚染を疑う）。
LOCAL_VS_GLOBAL_SIGMA_THRESHOLD = 3.0


def build_star_mask(
    shape: tuple[int, int], x: np.ndarray, y: np.ndarray, radius: float
) -> np.ndarray:
    """
    カタログ星の位置を中心とする半径radius(px)の円盤をTrueとするマスクを作る。
    4.2節：Background2Dのメッシュ統計量計算時に、検出済みの星の光が混入しない
    よう、この位置をマスクした上で背景を推定する。
    """
    ny, nx = shape
    mask = np.zeros((ny, nx), dtype=bool)
    r2 = radius**2
    half = int(np.ceil(radius)) + 1
    for xi, yi in zip(x, y):
        xi_i, yi_i = int(round(xi)), int(round(yi))
        x0, x1 = max(0, xi_i - half), min(nx, xi_i + half + 1)
        y0, y1 = max(0, yi_i - half), min(ny, yi_i + half + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        sub_yy, sub_xx = np.mgrid[y0:y1, x0:x1]
        d2 = (sub_xx - xi) ** 2 + (sub_yy - yi) ** 2
        mask[y0:y1, x0:x1] |= d2 <= r2
    return mask


@dataclass
class BackgroundResult:
    background: np.ndarray
    background_rms: np.ndarray
    data_bkgsub: np.ndarray
    box_size: int
    filter_size: int
    gradient_before_pct: float
    gradient_after_pct: float


def _gradient_pct(arr: np.ndarray) -> float:
    """仕様書1章の定義（画面内最大−最小／中央値、%）に合わせた勾配指標。"""
    med = np.median(arr)
    if med == 0:
        return float("nan")
    return float((np.max(arr) - np.min(arr)) / med * 100.0)


def subtract_global_background(
    data: np.ndarray,
    box_size: int = DEFAULT_BOX_SIZE,
    filter_size: int = DEFAULT_FILTER_SIZE,
    mask: np.ndarray | None = None,
) -> BackgroundResult:
    """
    仕様書4.2節・1段階目：Background2Dによる大域勾配モデルの除去。
    mask（検出済み星の位置、Trueが除外対象）を渡すと、そのピクセルは
    メッシュの統計量計算から除外される（星の光の混入を防ぐ、4.2節で必須化）。
    """
    sigma_clip = SigmaClip(sigma=3.0)
    bkg_estimator = SExtractorBackground()
    bkg = Background2D(
        data,
        box_size=box_size,
        filter_size=filter_size,
        sigma_clip=sigma_clip,
        bkg_estimator=bkg_estimator,
        mask=mask,
        exclude_percentile=100.0,
    )
    data_bkgsub = data - bkg.background

    # 補正後に勾配が残っていないかの検証用に、補正後データへ再度Background2Dを当てる
    bkg_residual = Background2D(
        data_bkgsub,
        box_size=box_size,
        filter_size=filter_size,
        sigma_clip=sigma_clip,
        bkg_estimator=bkg_estimator,
        mask=mask,
        exclude_percentile=100.0,
    )

    # 補正後の残留勾配は、それ自体の中央値がほぼ0になるため自己正規化すると
    # 不安定（分母が0近傍）になる。元の背景レベル（中央値）を基準に正規化する。
    original_median = float(np.median(bkg.background))
    residual_range = float(np.max(bkg_residual.background) - np.min(bkg_residual.background))
    gradient_after_pct = (
        residual_range / original_median * 100.0 if original_median != 0 else float("nan")
    )

    return BackgroundResult(
        background=bkg.background,
        background_rms=bkg.background_rms,
        data_bkgsub=data_bkgsub,
        box_size=box_size,
        filter_size=filter_size,
        gradient_before_pct=_gradient_pct(bkg.background),
        gradient_after_pct=gradient_after_pct,
    )


@dataclass
class AdaptiveBackgroundResult:
    adaptive_bkg: np.ndarray  # 採用した局所背景値（data_bkgsub基準、0=大域モデルのみ採用）
    local_median: np.ndarray  # annulusのシグマクリップ中央値（生の値）
    local_std: np.ndarray
    used_local: np.ndarray  # True: 局所annulusを採用, False: 乖離大のため大域モデル（0）を採用
    threshold: np.ndarray  # 星ごとの許容乖離幅（sigma_threshold × 背景RMS）


def compute_adaptive_local_background(
    data_bkgsub: np.ndarray,
    background_rms: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    r_in: np.ndarray,
    r_out: np.ndarray,
    sigma_threshold: float = LOCAL_VS_GLOBAL_SIGMA_THRESHOLD,
) -> AdaptiveBackgroundResult:
    """
    仕様書4.2節「視野が極端に密な場合の注意」：局所annulus推定値と、
    マスク済み大域2Dモデルの予測値（= data_bkgsubの定義よりこの時点で0）との
    乖離を確認し、乖離が背景RMSのsigma_threshold倍を超える場合は
    近傍星による汚染を疑い、局所annulusによる補正を採用せず大域モデル
    （= 追加補正なし、0）をそのまま使う。乖離が小さい場合のみ局所annulusの
    中央値を仕上げ補正として採用する。
    """
    n = len(x)
    medians = np.full(n, np.nan)
    stds = np.full(n, np.nan)
    # 半径が同じ星はまとめて計算する（1個ずつの計算と結果は同一で、約13倍速い）
    r_in, r_out = np.asarray(r_in, dtype=float), np.asarray(r_out, dtype=float)
    for ri, ro in {(a, b) for a, b in zip(r_in.tolist(), r_out.tolist())}:
        same = np.where((r_in == ri) & (r_out == ro))[0]
        annulus = CircularAnnulus(np.column_stack([x[same], y[same]]), r_in=ri, r_out=ro)
        stats = ApertureStats(data_bkgsub, annulus, sigma_clip=SigmaClip(sigma=3.0))
        medians[same] = stats.median
        stds[same] = stats.std

    ny, nx = data_bkgsub.shape
    xi = np.clip(np.round(x).astype(int), 0, nx - 1)
    yi = np.clip(np.round(y).astype(int), 0, ny - 1)
    rms_at_pos = background_rms[yi, xi]
    threshold = sigma_threshold * rms_at_pos

    used_local = np.abs(medians) <= threshold
    adaptive = np.where(used_local, medians, 0.0)

    return AdaptiveBackgroundResult(
        adaptive_bkg=adaptive,
        local_median=medians,
        local_std=stds,
        used_local=used_local,
        threshold=threshold,
    )


def local_background_stats(
    data_bkgsub: np.ndarray, x: np.ndarray, y: np.ndarray, r_in: np.ndarray, r_out: np.ndarray
):
    """
    仕様書4.2節・2段階目：各星ごとにannulus内でシグマクリップ中央値を局所推定する。
    r_in, r_out は星ごとに異なってよい（FWHM依存のため）配列。
    戻り値: (local_median, local_std) 各star毎。
    """
    medians = np.full(len(x), np.nan)
    stds = np.full(len(x), np.nan)
    for i in range(len(x)):
        annulus = CircularAnnulus((x[i], y[i]), r_in=r_in[i], r_out=r_out[i])
        stats = ApertureStats(data_bkgsub, annulus, sigma_clip=SigmaClip(sigma=3.0))
        medians[i] = stats.median
        stds[i] = stats.std
    return medians, stds


# --- 4.3: Centroid・位置決定 ---


@dataclass
class CentroidOffsetResult:
    dx: float
    dy: float
    dx_std: float
    dy_std: float
    n_used: int
    n_candidates: int
    per_star_dx: np.ndarray
    per_star_dy: np.ndarray
    slope_dx_vs_x: float
    slope_dy_vs_y: float


@dataclass
class IsolatedStarSelection:
    idx: np.ndarray
    nn_separation_px: np.ndarray
    required_separation_px: float
    achieved_min_separation_px: float
    relaxed: bool
    n_meeting_criterion: int
    n_candidates_in_bounds: int


def select_isolated_stars(
    x: np.ndarray,
    y: np.ndarray,
    gmag: np.ndarray,
    image_shape: tuple[int, int],
    aperture_radius_px: float,
    isolation_factor: float = 2.0,
    edge_margin_px: float = 40.0,
    n_target: int = 60,
    min_required: int = 15,
    target_mag: float | None = None,
) -> IsolatedStarSelection:
    """
    孤立した基準星を選ぶ（4.1節・4.3節・8章で共通の基準）。

    「孤立」の基準は8章の重星・ブレンド判定基準に統一し、固定px値ではなく
    aperture半径の isolation_factor 倍（既定2倍）を分離の必要条件とする。

    - 基準を満たす候補が min_required 個以上あれば、その中から選ぶ。
      target_mag が None の場合はGバンド等級が明るい順（5章の実効ゲイン較正用）、
      target_mag が指定された場合はその等級に近い順（4.1節のaperture半径較正用。
      aperture最適値は星の明るさに依存するため、限界等級付近の暫定見積もり
      target_magに近い星を優先する。2026-09-26追記：curve-of-growthに
      「明るい順優先」を使うと、分離基準の緩和で明るい星が混ざるたびに
      aperture最適値が動いてしまう問題が実データで確認されたための変更）。
    - min_required 個に満たない場合は、達成可能な最大分離まで基準を緩和し、
      relaxed=True と実際に達成した最小分離(achieved_min_separation_px)を記録する。
      銀河面方向等、視野が極端に密でこの基準を満たす星がほとんど存在しない場合の対応。
    """
    from scipy.spatial import cKDTree

    ny, nx = image_shape
    in_bounds = (
        (x > edge_margin_px)
        & (x < nx - edge_margin_px)
        & (y > edge_margin_px)
        & (y < ny - edge_margin_px)
    )
    candidate_idx = np.where(in_bounds)[0]
    required_sep = isolation_factor * aperture_radius_px

    if len(candidate_idx) == 0:
        return IsolatedStarSelection(
            idx=candidate_idx,
            nn_separation_px=np.array([]),
            required_separation_px=required_sep,
            achieved_min_separation_px=float("nan"),
            relaxed=True,
            n_meeting_criterion=0,
            n_candidates_in_bounds=0,
        )

    all_pts = np.column_stack([x, y])
    tree = cKDTree(all_pts)
    nn_dist, _ = tree.query(all_pts[candidate_idx], k=2)
    nn_separation = nn_dist[:, 1]

    meets = nn_separation >= required_sep
    n_meeting = int(np.sum(meets))

    if n_meeting >= min_required:
        pool_idx = candidate_idx[meets]
        pool_sep = nn_separation[meets]
        relaxed = False
        achieved_min_sep = required_sep
    else:
        order_by_sep = np.argsort(-nn_separation)
        n_take = min(max(min_required, n_meeting), len(candidate_idx))
        pool_idx = candidate_idx[order_by_sep[:n_take]]
        pool_sep = nn_separation[order_by_sep[:n_take]]
        relaxed = True
        achieved_min_sep = float(np.min(pool_sep)) if len(pool_sep) else float("nan")

    if target_mag is None:
        rank_key = gmag[pool_idx]  # 明るい順（昇順）
    else:
        rank_key = np.abs(gmag[pool_idx] - target_mag)  # target_magに近い順
    order = np.argsort(rank_key)
    final_idx = pool_idx[order[:n_target]]
    final_sep = pool_sep[order[:n_target]]

    return IsolatedStarSelection(
        idx=final_idx,
        nn_separation_px=final_sep,
        required_separation_px=required_sep,
        achieved_min_separation_px=achieved_min_sep,
        relaxed=relaxed,
        n_meeting_criterion=n_meeting,
        n_candidates_in_bounds=len(candidate_idx),
    )


def estimate_centroid_offset(
    data_bkgsub: np.ndarray,
    x_pred: np.ndarray,
    y_pred: np.ndarray,
    bright_idx: np.ndarray,
    search_box_size: int = 11,
) -> CentroidOffsetResult:
    """
    仕様書4.3節：明るい基準星のサブセットのみで個別centroid再フィットを行い、
    系統的オフセット(dx, dy)をシグマクリップした中央値として推定する。
    回転・スケール残差の必要性を判断するため、位置に対する残差の線形トレンドも報告する。
    """
    xb = x_pred[bright_idx]
    yb = y_pred[bright_idx]

    x_fit, y_fit = centroid_sources(
        data_bkgsub, xb, yb, box_size=search_box_size
    )

    raw_dx = x_fit - xb
    raw_dy = y_fit - yb

    valid = np.isfinite(raw_dx) & np.isfinite(raw_dy)

    mean_dx, med_dx, std_dx = sigma_clipped_stats(raw_dx[valid], sigma=3.0)
    mean_dy, med_dy, std_dy = sigma_clipped_stats(raw_dy[valid], sigma=3.0)

    # 位置依存性（回転・スケール残差の兆候）の簡易チェック：線形回帰の傾き
    def _slope(pos, resid):
        pos = pos[valid]
        resid = resid[valid]
        if len(pos) < 3 or np.std(pos) == 0:
            return 0.0
        return float(np.polyfit(pos, resid, 1)[0])

    slope_dx_vs_x = _slope(xb, raw_dx)
    slope_dy_vs_y = _slope(yb, raw_dy)

    return CentroidOffsetResult(
        dx=float(med_dx),
        dy=float(med_dy),
        dx_std=float(std_dx),
        dy_std=float(std_dy),
        n_used=int(np.sum(valid)),
        n_candidates=len(bright_idx),
        per_star_dx=raw_dx,
        per_star_dy=raw_dy,
        slope_dx_vs_x=slope_dx_vs_x,
        slope_dy_vs_y=slope_dy_vs_y,
    )


# --- 4.1: Aperture半径（curve-of-growth / S/N-vs-半径診断） ---


def measure_fwhm(
    data_bkgsub: np.ndarray, x: np.ndarray, y: np.ndarray, max_radius: int = 15
) -> np.ndarray:
    """明るい孤立星のサブセットについて、RadialProfileのGaussianフィットでFWHM(px)を実測する。"""
    radii = np.arange(1, max_radius)
    fwhms = np.full(len(x), np.nan)
    for i in range(len(x)):
        try:
            profile = RadialProfile(data_bkgsub, (x[i], y[i]), radii)
            fwhms[i] = profile.gaussian_fwhm
        except Exception:
            continue
    return fwhms


@dataclass
class CurveOfGrowthResult:
    radii_px: np.ndarray
    median_sn: np.ndarray
    sn_per_star: np.ndarray  # shape (n_stars, n_radii)
    star_idx: np.ndarray
    star_gmag: np.ndarray
    effective_gain_e_per_adu: float


def sn_vs_radius(
    data_bkgsub: np.ndarray,
    background_rms: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    gmag: np.ndarray,
    star_idx: np.ndarray,
    radii_px: np.ndarray,
    effective_gain_e_per_adu: float,
    annulus_in_scale: float = 3.0,
    annulus_out_scale: float = 5.0,
    fwhm_px: float = 3.7,
) -> CurveOfGrowthResult:
    """
    仕様書4.1節のcurve-of-growth解析（半径を変えてS/Nの変化を実データで確認）。
    仕様書5章のS/N式を用いるが、実効ゲインはここでは仕様書5章記載の初期近似値
    （CVF/スタック枚数）を暫定的に用いる（本確定は5章の較正後に行う）。
    """
    r_in = annulus_in_scale * fwhm_px
    r_out = annulus_out_scale * fwhm_px

    n_stars = len(star_idx)
    n_radii = len(radii_px)
    sn = np.full((n_stars, n_radii), np.nan)

    xs, ys = x[star_idx], y[star_idx]

    annulus = CircularAnnulus(list(zip(xs, ys)), r_in=r_in, r_out=r_out)
    ann_stats = ApertureStats(data_bkgsub, annulus, sigma_clip=SigmaClip(sigma=3.0))
    n_bkg = ann_stats.sum_aper_area.value

    # 4.2節：局所annulusと大域モデル（data_bkgsubの定義上0）の乖離が大きい星は
    # 近傍星による汚染を疑い、大域モデルの値（0）をそのまま使う。
    adaptive = compute_adaptive_local_background(
        data_bkgsub, background_rms, xs, ys,
        np.full(len(xs), r_in), np.full(len(xs), r_out),
    )
    local_bkg_median = adaptive.adaptive_bkg

    for j, radius in enumerate(radii_px):
        aperture = CircularAperture(list(zip(xs, ys)), r=radius)
        ap_stats = ApertureStats(data_bkgsub, aperture, local_bkg=local_bkg_median)
        n_pix = ap_stats.sum_aper_area.value
        s_raw = ap_stats.sum  # 背景差引後の合計（ADU相当、data units）
        s_e = s_raw * effective_gain_e_per_adu
        sigma_local_e = ann_stats.std * effective_gain_e_per_adu

        with np.errstate(invalid="ignore", divide="ignore"):
            denom = np.sqrt(np.abs(s_e) + n_pix * sigma_local_e**2 * (1 + n_pix / n_bkg))
            sn[:, j] = np.where(denom > 0, s_e / denom, np.nan)

    median_sn = np.nanmedian(sn, axis=0)

    return CurveOfGrowthResult(
        radii_px=radii_px,
        median_sn=median_sn,
        sn_per_star=sn,
        star_idx=star_idx,
        star_gmag=gmag[star_idx],
        effective_gain_e_per_adu=effective_gain_e_per_adu,
    )
