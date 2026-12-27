"""
フェーズB：パイプライン全体アーキテクチャの統合エントリーポイント（2章）。

これまで個別スクリプト（run_stage2_photometry.py, run_stage2b_ptc.py,
run_stage3_limiting_magnitude.py等）に分かれていた処理を、1つのエントリー
ポイントから実行できるようにする。

設計（2.2節・2.3節）：
- 観測条件（GAIN, ADCBITS, STACKCNT, EXPTIME）でcalibration_store.jsonを検索する。
  一致する較正済み条件があれば、aperture半径・実効ゲイン・画像端補正係数などの
  「コストの高い較正」をスキップし、そのまま forced photometry・フィットに進む
  （＝12.2〜12.4節の確認フローはスキップし、警告フラグとして記録するのみ）。
- 一致しない場合は「未較正条件」として明示し、既知の中から補外はせず、
  現行の12.2〜12.4節の確認フロー（＝要人間確認）を維持する。バッチ実行の
  都合上、実際に処理を中断することはしないが、結果には
  UNCALIBRATED_CONDITIONの警告を明示し、正式な較正の実施（および
  calibration_store.jsonへの登録）を推奨する形で出力する。
- 既知・未知いずれの場合も、明らかに異常な結果（フィット未収束、reduced chi^2が
  極端、限界等級が非現実的）は「安全装置」として警告する。閾値はフェーズAの
  追加データが揃うまでの暫定値（SAFETY_*定数、要将来見直し）。
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_store import (
    CalibrationEntry,
    ObservationConditions,
    find_matching_entry,
    load_store,
)
from catalog import fetch_gaia_catalog
from completeness import evaluate_completeness
from edge_calibration import fit_position_correction, PositionCorrection
from fitting import fit_sn_vs_magnitude, find_limiting_magnitude, sn_model
from forced_photometry_full import NOISE_SCALE_MIN_POINTS, run_forced_photometry
from gain_calibration import (
    GAIN_BASIS_STACK_TOTAL,
    calibrate_effective_gain,
    header_based_total_gain,
    measure_aperture_flux,
    stored_gain_to_total,
    total_gain_from_frame_ratio,
)
from photometry import (
    build_star_mask,
    estimate_centroid_offset,
    measure_fwhm,
    select_isolated_stars,
    sn_vs_radius,
    subtract_global_background,
)
from gain_calibration import calibrate_effective_gain as calibrate_effective_gain_cross_star
from ptc_calibration import calibrate_gain_ptc, measure_flux_across_subframes
from quality_flags import assess_saturation_flattop, build_master_dark, find_hot_pixels, flag_hot_pixel_proximity
from validation import InputValidationError, check_calibration_frame_dates, validate_fits_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _show_path(path: Path) -> str:
    """表示用のパス。プロジェクトの外（exeで実行したときなど）なら、そのままのパスを返す。"""
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)

# --- 2.3節：安全装置の暫定しきい値（フェーズAの追加データが揃うまでの仮値） ---
SAFETY_REDUCED_CHI2_RANGE = (0.5, 2.0)
SAFETY_LIMITING_MAG_RANGE = (5.0, 22.0)  # S/N=5基準でのGバンド限界等級の妥当範囲（暫定）
SAFETY_COLOR_TERM_RANGE = (-2.0, 2.0)  # 色項aの妥当範囲（暫定、桁違いの異常値を検出する目的）
SAFETY_MIN_FIT_STARS = 30  # フィット使用星数がこれ未満の場合はフィット結果自体を信頼しない（暫定）

# Hot pixel判定のシグマ倍率（Sirilと同基準の一般的な統計的慣習値で、GAIN/ADCBITS等の
# 観測条件にもセンサー温度にも依存しない固定値。マスターダーク自体は毎回その夜の
# 生ダークフレームから再構築するため、この定数はcalibration_store.jsonの較正値
# としては扱わない（2026-09-26、ユーザー指摘により較正ストアから分離）。
HOT_PIXEL_SIGMA_THRESHOLD = 3.0

# --- フル較正（未知の条件・force_recalibrate時）で使うブートストラップ値 ---
BOOTSTRAP_APERTURE_PX = 5.5  # 4.1節の初期値レンジ（5〜6px）の中間値
BOOTSTRAP_ISOLATION_FACTOR = 2.0
CURVE_OF_GROWTH_RADII = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0])
GAIN_CROSS_CHECK_DISAGREEMENT_FACTOR = 3.0  # 較正手法間の不一致を警告する倍率しきい値（暫定）

# --- 4.1節（2026-09-26追記）：aperture半径較正用サンプルの選定基準 ---
# curve-of-growthに「明るい順優先」を使うと、孤立基準の緩和で明るい星が
# 混ざるたびにaperture最適値が動いてしまう問題が実データで確認された。
# 代わりに、限界等級の暫定見積もり（精密である必要はない）の付近の等級を
# 優先する。この初期値は20260911データでの実測結果（S/N=5限界等級）に基づく
# 粗い目安であり、次回以降のデータで更新してよい。
PROVISIONAL_LIMITING_MAG_ESTIMATE = 15.5
APERTURE_CALIBRATION_MAG_WINDOW_HALF_WIDTH = 1.75  # 仕様書指定の1.5〜2等の中間値


@dataclass
class PipelineWarning:
    level: str  # "info" | "warning" | "safety"
    message: str


@dataclass
class PipelineResult:
    fits_path: Path
    out_dir: Path
    known_condition: bool
    conditions: ObservationConditions
    calibration_entry: CalibrationEntry | None
    warnings: list[PipelineWarning] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def _default_calibration_values() -> dict:
    """未較正条件の場合に使う、仕様書記載の初期値（あくまで暫定・要正式較正）。"""
    return {
        "aperture_radius_px": 5.5,  # 4.1節の初期値レンジ（5〜6px）の中間値
        "effective_gain_e_per_unit": None,  # 未較正時は画像ごとに導出する
        "effective_gain_basis": GAIN_BASIS_STACK_TOTAL,
        "isolation_factor": 2.0,
        "background_box_size": 150,
        "background_filter_size": 3,
        "edge_correction_slope_per_px": 0.0,  # 未較正時は補正なし（中立）とする
        "edge_correction_intercept": 1.0,
        "blend_factor": 2.0,
        "ruwe_threshold": 1.4,
        "saturation_candidate_peak_threshold": 0.85,
        "saturation_peak_ratio_threshold": 0.85,
        "fwhm_reference_px": 3.7,
        "gaia_mag_limit": 19.0,
    }


def run_pipeline(
    fits_path: Path,
    raw_session_dir: Path | None = None,
    store_path=None,
    force_recalibrate: bool = False,
    out_dir: Path | None = None,
) -> PipelineResult:
    fits_path = Path(fits_path)
    out_dir = Path(out_dir) if out_dir is not None else OUTPUTS_DIR / fits_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    warns: list[PipelineWarning] = []

    def warn(level, msg):
        warns.append(PipelineWarning(level, msg))
        print(f"  [{level.upper()}] {msg}")

    print(f"対象ファイル: {fits_path.name}")

    # --- 1章: 入力検証 ---
    print("\n[1章] 入力検証")
    val_result = validate_fits_input(str(fits_path))
    header = val_result.header
    if not val_result.passed:
        for e in val_result.errors:
            warn("safety", f"1章の必須チェック不合格: {e}")
        reasons = "\n".join(f"- {e}" for e in val_result.errors)
        raise InputValidationError(
            f"このファイルは入力データ検証（1章）で使用不可と判定されました。\n{reasons}"
        )
    for w in val_result.warnings:
        warn("info", w)

    # --- 1章項目3: キャリブレーションフレーム撮影日チェック（raw_session_dirが分かれば） ---
    if raw_session_dir is not None:
        try:
            date_check = check_calibration_frame_dates(
                Path(raw_session_dir) / "lights", Path(raw_session_dir) / "darks",
                Path(raw_session_dir) / "flats", Path(raw_session_dir) / "biases",
            )
            if date_check.requires_confirmation:
                for m in date_check.mismatches:
                    warn("warning", f"キャリブレーションフレーム日付不一致: {m}")
            else:
                print("  キャリブレーションフレームの撮影日: 問題なし")
        except (FileNotFoundError, ValueError) as exc:
            warn("info", f"キャリブレーションフレーム日付チェックをスキップ: {exc}")

    with fits.open(fits_path) as hdul:
        data = hdul[0].data.astype(np.float64)
    ny, nx = data.shape

    # --- 2.2節: 較正値ルックアップ ---
    print("\n[2.2節] 較正値ルックアップ")
    conditions = ObservationConditions.from_header(header)
    print(f"  観測条件: GAIN={conditions.gain}, ADCBITS={conditions.adcbits}, "
          f"STACKCNT={conditions.stackcnt}, EXPTIME={conditions.exptime_s}s, "
          f"CCD-TEMP={conditions.ccd_temp_c}")
    store = load_store(store_path) if store_path else load_store()

    if force_recalibrate:
        entry = None
        known_condition = False
        cal = _default_calibration_values()
        warn("warning",
             "FORCE_RECALIBRATE: --force-recalibrateが指定されたため、既知の条件が"
             "見つかってもルックアップを使わず、フル較正パスを通します"
             "（意図的な再検証のためのオプション）。")
    else:
        entry = find_matching_entry(conditions, store)
        if entry is not None:
            known_condition = True
            cal = dict(entry.values)
            print(f"  既知の条件と一致（較正元: {entry.calibrated_on}, {entry.calibrated_date}）。"
                  "コストの高い較正（curve-of-growth・星間分散法/PTC法・画像端補正フィット）をスキップします。")
        else:
            known_condition = False
            cal = _default_calibration_values()
            warn("warning",
                 "UNCALIBRATED_CONDITION: この観測条件（GAIN/ADCBITS/STACKCNT/EXPTIMEの組合せ）は"
                 "ルックアップテーブルに未登録です。フル較正パスを実行します。")

    aperture_radius_px = cal["aperture_radius_px"]
    isolation_factor = cal["isolation_factor"]

    # --- カタログ取得（3章） ---
    print("\n[3章] Gaia DR3カタログ")
    csv_path = out_dir / "gaia_catalog_raw.csv"
    if csv_path.exists():
        gaia_table = Table.read(csv_path, format="csv")
    else:
        gaia_table, _ = fetch_gaia_catalog(header, mag_limit=cal["gaia_mag_limit"])
        gaia_table.write(csv_path, format="csv", overwrite=True)
    print(f"  カタログ件数: {len(gaia_table)}")

    wcs = WCS(header)
    ra = np.asarray(gaia_table["ra"], dtype=np.float64)
    dec = np.asarray(gaia_table["dec"], dtype=np.float64)
    gmag = np.asarray(gaia_table["phot_g_mean_mag"], dtype=np.float64)
    x_pred, y_pred = wcs.all_world2pix(ra, dec, 0)

    # --- 4.2節: 背景推定（画像ごとに毎回実施） ---
    print("\n[4.2節] 背景推定")
    star_mask = build_star_mask((ny, nx), x_pred, y_pred, radius=3.0 * cal["fwhm_reference_px"])
    bkg_result = subtract_global_background(
        data, box_size=cal["background_box_size"], filter_size=cal["background_filter_size"], mask=star_mask,
    )
    print(f"  背景勾配: 補正前{bkg_result.gradient_before_pct:.1f}% -> 補正後{bkg_result.gradient_after_pct:.1f}%")

    def _filter_unsaturated(idx, peak_threshold=0.95, half_box=3):
        keep = []
        for i in idx:
            xi, yi = int(round(x_pred[i])), int(round(y_pred[i]))
            if 0 <= yi < ny and 0 <= xi < nx:
                cutout = data[max(0, yi - half_box):yi + half_box + 1, max(0, xi - half_box):xi + half_box + 1]
                if cutout.size > 0 and np.nanmax(cutout) < peak_threshold:
                    keep.append(i)
        return np.array(keep, dtype=idx.dtype)

    def _isolate_and_measure(aperture_for_isolation):
        """孤立星選定→飽和星除外→centroidオフセット→FWHM実測を1セットで行う。"""
        sel = select_isolated_stars(
            x_pred, y_pred, gmag, image_shape=(ny, nx),
            aperture_radius_px=aperture_for_isolation, isolation_factor=isolation_factor,
            edge_margin_px=40, n_target=150, min_required=15,
        )
        b_idx = _filter_unsaturated(sel.idx)
        if len(b_idx) < 5:
            warn("safety", "孤立星候補が少なすぎるためcentroidオフセット推定ができません。")
            raise RuntimeError("孤立星候補不足。")
        cen = estimate_centroid_offset(bkg_result.data_bkgsub, x_pred, y_pred, b_idx)
        xc = x_pred + cen.dx
        yc = y_pred + cen.dy
        fw_sample = b_idx[:30]
        fw = measure_fwhm(bkg_result.data_bkgsub, xc[fw_sample], yc[fw_sample])
        valid_fw = fw[np.isfinite(fw) & (fw > 0) & (fw < 15)]
        fw_median = float(np.median(valid_fw)) if len(valid_fw) >= 3 else cal["fwhm_reference_px"]
        return b_idx, cen, xc, yc, fw_median

    def _calibrate_gain_and_aperture(b_idx, xc, yc, fw_median, r_in_, r_out_, aperture_for_flux, label):
        """5章の実効ゲイン較正・4.1節のcurve-of-growthを1セット実行する。"""
        flux_boot = measure_aperture_flux(
            bkg_result.data_bkgsub, xc[b_idx], yc[b_idx],
            aperture_for_flux, r_in_, r_out_, background_rms=bkg_result.background_rms,
        )

        cross_star_gain_result = calibrate_effective_gain_cross_star(flux_boot.s_raw, gmag[b_idx])
        if cross_star_gain_result.fit_ok:
            print(f"  [{label}][診断] 星間分散法によるゲイン: {cross_star_gain_result.effective_gain_e_per_adu:.6f}")
        else:
            print(f"  [{label}][診断] 星間分散法: フィット不安定")

        egainsav_gain = None
        k_median = None
        ptc_gain_result = None
        raw_light_paths = sorted((Path(raw_session_dir) / "lights").glob("*.fits")) if raw_session_dir else []
        if raw_light_paths and header.get("EGAINSAV") is not None:
            try:
                per_star_mean, per_star_var, n_frames_used = measure_flux_across_subframes(
                    raw_light_paths, xc[b_idx], yc[b_idx], naxis2=ny,
                    aperture_radius_px=aperture_for_flux, r_in=r_in_, r_out=r_out_,
                )
                ptc_gain_result = calibrate_gain_ptc(per_star_mean, per_star_var, n_frames_used)
                valid_k = (flux_boot.s_raw > 0) & (per_star_mean > 0) & np.isfinite(per_star_mean)
                if np.sum(valid_k) >= 5:
                    k_median = float(np.median(per_star_mean[valid_k] / flux_boot.s_raw[valid_k]))
                    egainsav_gain = total_gain_from_frame_ratio(
                        float(header["EGAINSAV"]), k_median, conditions.stackcnt)
                    print(f"  [{label}][採用候補] EGAINSAV x K x STACKCNT = {egainsav_gain:.4f} "
                          f"(EGAINSAV={header['EGAINSAV']}, K中央値={k_median:.2f}, "
                          f"STACKCNT={conditions.stackcnt}, "
                          f"raw個別フレーム{len(raw_light_paths)}枚)")
                if ptc_gain_result.fit_ok:
                    print(f"  [{label}][診断] サブフレームPTC法によるゲイン(raw単位): "
                          f"{ptc_gain_result.gain_raw_e_per_adu:.6f}")
                    if k_median is not None:
                        ptc_total = total_gain_from_frame_ratio(
                            ptc_gain_result.gain_raw_e_per_adu, k_median, conditions.stackcnt)
                        print(f"  [{label}][診断] PTC法 x K x STACKCNT = {ptc_total:.4f}（比較用）")
                else:
                    print(f"  [{label}][診断] サブフレームPTC法: フィット不安定")
            except Exception as exc:
                warn("info", f"[{label}] サブフレームを使ったゲイン較正でエラー: {exc}")
        else:
            warn("info", f"[{label}] raw個別ライトフレームが見つからないため、"
                          "EGAINSAV x K法・PTC法をスキップしました。")

        if egainsav_gain is not None and np.isfinite(egainsav_gain) and egainsav_gain > 0:
            eff_gain = egainsav_gain
            method = "EGAINSAV x K x STACKCNT"
        elif cross_star_gain_result.fit_ok and cross_star_gain_result.effective_gain_e_per_adu > 0:
            eff_gain = cross_star_gain_result.effective_gain_e_per_adu
            method = "星間分散法"
            warn("warning", f"[{label}] 実効ゲインを星間分散法で決定しました。過去のデータでは視野"
                             "混雑度で不安定になった実績があるため、診断プロット・数値を必ず確認してください。")
        else:
            eff_gain = header_based_total_gain(header, conditions.stackcnt)
            method = "ヘッダー計算 EGAINSAV x 65535 x STACKCNT（最終手段）"
            warn("warning", f"[{label}] 実効ゲインを画像から較正できず、ヘッダーから計算した近似値"
                             f"（{eff_gain:.1f}）を使います。結果の信頼性は低いです。")
        print(f"  [{label}] -> 採用する実効ゲイン: {eff_gain:.4f}（{method}）")

        cand = {}
        if egainsav_gain and np.isfinite(egainsav_gain):
            cand["EGAINSAV x K x STACKCNT"] = egainsav_gain
        if cross_star_gain_result.fit_ok:
            cand["星間分散法"] = cross_star_gain_result.effective_gain_e_per_adu
        if len(cand) >= 2:
            values = list(cand.values())
            if max(values) / max(min(values), 1e-12) > GAIN_CROSS_CHECK_DISAGREEMENT_FACTOR:
                warn("warning", f"[{label}] 実効ゲインの較正手法間で{GAIN_CROSS_CHECK_DISAGREEMENT_FACTOR}倍"
                                 f"以上の不一致があります: {cand}。視野混雑度等の影響を要確認。")

        # --- 4.1節（2026-09-26追記）: aperture半径較正用サンプルは「明るい順優先」
        # ではなく、限界等級の暫定見積もり付近の等級を優先する専用の孤立星選定を
        # 別途行う（b_idxをそのまま使うとゲイン較正用の明るさ偏りを引き継いでしまう）。
        cog_selection = select_isolated_stars(
            x_pred, y_pred, gmag, image_shape=(ny, nx),
            aperture_radius_px=aperture_for_flux, isolation_factor=isolation_factor,
            edge_margin_px=40, n_target=60, min_required=15,
            target_mag=PROVISIONAL_LIMITING_MAG_ESTIMATE,
        )
        cog_candidate_idx = _filter_unsaturated(cog_selection.idx)
        mag_window = (
            np.abs(gmag[cog_candidate_idx] - PROVISIONAL_LIMITING_MAG_ESTIMATE)
            <= APERTURE_CALIBRATION_MAG_WINDOW_HALF_WIDTH
        )
        cog_sample_idx = cog_candidate_idx[mag_window]
        if len(cog_sample_idx) < 10:
            # 目標窓に十分な星がなければ、達成可能な範囲でtarget_magに近い順に埋める
            cog_sample_idx = cog_candidate_idx[: min(30, len(cog_candidate_idx))]
            warn("info", f"[{label}] aperture較正サンプルが目標窓（G="
                         f"{PROVISIONAL_LIMITING_MAG_ESTIMATE - APERTURE_CALIBRATION_MAG_WINDOW_HALF_WIDTH:.1f}"
                         f"〜{PROVISIONAL_LIMITING_MAG_ESTIMATE + APERTURE_CALIBRATION_MAG_WINDOW_HALF_WIDTH:.1f}"
                         f"）に{len(cog_sample_idx)}個しかなく、目標に近い順で補いました。")
        # curve-of-growthはxc, ycの座標系（この関数に渡されたcentroidオフセット反映済み
        # のもの）に対応するインデックスが必要。cog_selectionはx_pred,y_pred基準で
        # 選んでいるが、centroidオフセットは全星でほぼ一定なので、そのままb_idxと
        # 同じインデックス空間（カタログ全体）として扱ってよい。
        print(f"  [{label}] curve-of-growthサンプル: {len(cog_sample_idx)}個"
              f"（目標等級G={PROVISIONAL_LIMITING_MAG_ESTIMATE:.1f}"
              f"±{APERTURE_CALIBRATION_MAG_WINDOW_HALF_WIDTH:.2f}、"
              f"実際のG範囲={gmag[cog_sample_idx].min():.2f}〜{gmag[cog_sample_idx].max():.2f}）")

        cog_res = sn_vs_radius(
            bkg_result.data_bkgsub, bkg_result.background_rms,
            xc, yc, gmag, cog_sample_idx, CURVE_OF_GROWTH_RADII,
            effective_gain_e_per_adu=eff_gain, fwhm_px=fw_median,
        )
        peak_idx_ = int(np.nanargmax(cog_res.median_sn))
        new_aperture = float(cog_res.radii_px[peak_idx_])
        print(f"  [{label}] -> curve-of-growthのピーク半径: {new_aperture:.1f}px")

        fig, ax = plt.subplots(figsize=(6, 4))
        for i in range(cog_res.sn_per_star.shape[0]):
            ax.plot(cog_res.radii_px, cog_res.sn_per_star[i], color="gray", alpha=0.15, lw=0.7)
        ax.plot(cog_res.radii_px, cog_res.median_sn, color="C1", lw=2, marker="o")
        ax.axvline(new_aperture, color="C1", ls="--", label=f"peak={new_aperture:.1f}px")
        ax.set_xlabel("Aperture radius (px)")
        ax.set_ylabel("S/N (median)")
        ax.set_title(f"Curve of growth [{label}] - {fits_path.stem}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"recalibration_curve_of_growth_{label}.png", dpi=150)
        plt.close(fig)
        print(f"  [{label}] -> 診断プロット保存: recalibration_curve_of_growth_{label}.png")

        return eff_gain, method, new_aperture

    # --- 孤立星選定・centroidオフセット・FWHM実測（画像ごとに毎回実施） ---
    bright_idx, centroid_result, x_corr, y_corr, fwhm_median = _isolate_and_measure(aperture_radius_px)
    print(f"\n[4.3節] Centroidオフセット: dx={centroid_result.dx:+.3f}px, dy={centroid_result.dy:+.3f}px")
    print(f"[FWHM] 実測値: {fwhm_median:.2f}px（参考: 較正時の値 {cal['fwhm_reference_px']}px）")
    r_in, r_out = 3.0 * fwhm_median, 5.0 * fwhm_median

    # --- 5章・4.1節: フル較正（未知の条件・force_recalibrate時のみ） ---
    # 既知条件の値をそのまま使わず、このデータから実効ゲイン・aperture半径を
    # 実際に導出する。自動で値を決めて処理を継続するが、必ず診断プロット・
    # 数値を出力するので、calibration_store.jsonへ正式登録する前に人間が
    # レビューすること（2026-09-26、ユーザー指摘によりforce_recalibrate新設）。
    #
    # 反復ロジック（2026-09-26、ユーザー提案により追加）：ブートストラップ半径
    # （5.5px）による孤立星選定は分離基準が厳しく、明るい星に偏った・低S/Nの
    # FWHM測定になりがちなことが実データで判明済み（4.1節「既知の限界」）。
    # 1回目のcurve-of-growthで得たaperture半径で孤立星選定をやり直し、FWHMが
    # 変化するかを確認する（最大2回のみ、無限ループにはしない）。
    if not known_condition:
        print("\n[5章・4.1節] フル較正モード：この画像データから実効ゲイン・aperture半径を導出します")
        print("  （自動決定値です。calibration_store.jsonへ登録する前に診断プロットを必ずレビューしてください）")

        effective_gain, gain_method, aperture_radius_px = _calibrate_gain_and_aperture(
            bright_idx, x_corr, y_corr, fwhm_median, r_in, r_out, aperture_radius_px, "round1",
        )
        fwhm_round1 = fwhm_median

        print("\n  [反復] round1のaperture半径で孤立星選定・FWHM・較正をやり直し、収束を確認します")
        bright_idx, centroid_result, x_corr, y_corr, fwhm_median = _isolate_and_measure(aperture_radius_px)
        r_in, r_out = 3.0 * fwhm_median, 5.0 * fwhm_median
        print(f"  [round2] Centroidオフセット: dx={centroid_result.dx:+.3f}px, dy={centroid_result.dy:+.3f}px")
        print(f"  [round2] FWHM再測定値: {fwhm_median:.2f}px（round1: {fwhm_round1:.2f}px）")

        effective_gain, gain_method, aperture_radius_px_v2 = _calibrate_gain_and_aperture(
            bright_idx, x_corr, y_corr, fwhm_median, r_in, r_out, aperture_radius_px, "round2",
        )

        fwhm_rel_change = abs(fwhm_median - fwhm_round1) / fwhm_round1 if fwhm_round1 else 0.0
        aperture_rel_change = (
            abs(aperture_radius_px_v2 - aperture_radius_px) / aperture_radius_px if aperture_radius_px else 0.0
        )
        print(f"\n  [収束チェック] FWHM変化率: {fwhm_rel_change*100:.1f}%"
              f"（{fwhm_round1:.2f}px -> {fwhm_median:.2f}px）、"
              f"aperture半径変化率: {aperture_rel_change*100:.1f}%"
              f"（{aperture_radius_px:.1f}px -> {aperture_radius_px_v2:.1f}px）")
        if fwhm_rel_change > 0.10 or aperture_rel_change > 0.10:
            warn("warning", f"反復2回でもFWHM（変化率{fwhm_rel_change*100:.1f}%）またはaperture半径"
                             f"（変化率{aperture_rel_change*100:.1f}%）が収束していません（暫定閾値10%）。"
                             "ブートストラップ半径由来の低S/Nバイアスが残っている可能性があるため、"
                             "診断プロットを確認し、必要ならさらに反復するか手動でレビューしてください。")
        else:
            print("  収束を確認しました。")
        aperture_radius_px = aperture_radius_px_v2

    # --- 8章: 画像端位置補正 ---
    if known_condition:
        position_correction = PositionCorrection(
            slope=cal["edge_correction_slope_per_px"], intercept=cal["edge_correction_intercept"],
        )
        print(f"\n[8章] 画像端位置補正: 既知の値を再利用 "
              f"(slope={position_correction.slope:.3e}/px, intercept={position_correction.intercept:.4f})")
    else:
        print("\n[8章] 画像端位置補正: 未較正のため、この画像データから簡易に再較正します")
        edge_selection = select_isolated_stars(
            x_pred, y_pred, gmag, image_shape=(ny, nx),
            aperture_radius_px=aperture_radius_px, isolation_factor=isolation_factor,
            edge_margin_px=15, n_target=600, min_required=15,
        )
        edge_idx = _filter_unsaturated(edge_selection.idx)
        edge_idx = edge_idx[(gmag[edge_idx] > 10) & (gmag[edge_idx] < 16)]
        xe, ye = x_corr[edge_idx], y_corr[edge_idx]
        cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
        dist_e = np.hypot(xe - cx, ye - cy)
        flux_r3 = measure_aperture_flux(bkg_result.data_bkgsub, xe, ye, aperture_radius_px, r_in, r_out,
                                         background_rms=bkg_result.background_rms)
        flux_r6 = measure_aperture_flux(bkg_result.data_bkgsub, xe, ye, 2.0 * aperture_radius_px, r_in, r_out,
                                         background_rms=bkg_result.background_rms)
        valid_e = (flux_r6.s_raw > 0) & (flux_r3.s_raw > 0)
        if np.sum(valid_e) >= 10:
            position_correction = fit_position_correction(
                dist_e[valid_e], flux_r3.s_raw[valid_e] / flux_r6.s_raw[valid_e]
            )
        else:
            warn("warning", "画像端補正の再較正に十分な星がなく、補正なし（中立）で続行します。")
            position_correction = PositionCorrection(slope=0.0, intercept=1.0)

    # --- 4章・5章・8章: 全カタログ星のforced photometry ---
    # known_conditionの場合はルックアップ値、そうでない場合は上のフル較正
    # ブロックで導出したeffective_gain（ローカル変数）をそのまま使う。
    if known_condition:
        effective_gain, was_per_frame = stored_gain_to_total(cal, conditions.stackcnt)
        if was_per_frame:
            warn("warning", "較正ストアの実効ゲインが1枚分の値（effective_gain_basisの記載なし）だったため、"
                            f"STACKCNT={conditions.stackcnt}倍して合計電子数の換算にしました。"
                            "較正ストアの更新を推奨します。")

    print(f"\n全カタログ星（{len(gaia_table)}個）に forced photometry を実行中...")
    print(f"  使用するFWHM: {fwhm_median:.2f}px（annulus内径={3.0*fwhm_median:.2f}px, "
          f"外径={5.0*fwhm_median:.2f}px）, aperture半径: {aperture_radius_px:.1f}px")
    fp = run_forced_photometry(
        data, bkg_result.data_bkgsub, bkg_result.background_rms, gaia_table,
        x_corr, y_corr, aperture_radius_px, fwhm_median, effective_gain,
        position_correction,
        blend_factor=cal["blend_factor"], ruwe_threshold=cal["ruwe_threshold"],
        saturation_threshold=cal["saturation_candidate_peak_threshold"],
    )
    stars = fp.table
    print(f"  背景ノイズの実測/式: {fp.noise_scale:.2f}（星のない場所{fp.n_empty}点。星ごとのS/Nに反映）")
    if fp.n_empty < NOISE_SCALE_MIN_POINTS:
        warn("warning", f"星のない場所が{fp.n_empty}点しかなく、背景ノイズの実測ができませんでした。"
                        "stars.csvのsnは大きめに出ている可能性があります（限界等級には影響しません）。")

    # --- 8章: Hot pixel（マスターダークが手に入る場合のみ） ---
    hot_pixel_flag = np.zeros(len(stars), dtype=bool)
    if raw_session_dir is not None:
        dark_paths = sorted((Path(raw_session_dir) / "darks").glob("*.fits"))
        if dark_paths:
            master_dark = build_master_dark(dark_paths)
            hot_pixel_mask = find_hot_pixels(master_dark, sigma_threshold=HOT_PIXEL_SIGMA_THRESHOLD)
            hot_pixel_flag = flag_hot_pixel_proximity(hot_pixel_mask, x_corr, y_corr, naxis2=ny, radius=aperture_radius_px)
            print(f"\n[8章] Hot pixel: {np.sum(hot_pixel_flag)}個の星がフラグされました")
        else:
            warn("info", "ダークフレームが見つからずhot pixel判定をスキップしました。")
    else:
        warn("info", "raw_session_dir未指定のためhot pixel判定をスキップしました。")

    # --- 8章: 飽和星（flat-top判定） ---
    candidate_idx = np.where(stars["in_image"] & stars["peak_high_flag"])[0]
    sat_result = assess_saturation_flattop(
        data, x_corr, y_corr, fwhm_median, candidate_idx,
        peak_ratio_threshold=cal["saturation_peak_ratio_threshold"],
    )
    saturated_flag = np.zeros(len(stars), dtype=bool)
    saturated_flag[candidate_idx] = sat_result.flat_top_flag
    print(f"[8章] 飽和星（flat-top）: {np.sum(saturated_flag)}/{len(candidate_idx)}候補")

    stars["hot_pixel_flag"] = hot_pixel_flag
    stars["saturated_flag"] = saturated_flag

    clean = (
        stars["in_image"] & (~stars["blend_flag"]) & (~stars["saturated_flag"])
        & (~stars["non_point_source_flag"]) & (~stars["hot_pixel_flag"])
    )
    print(f"\nフィット対象（フラグなし・視野内）: {np.sum(clean)}/{len(stars)}")

    # --- 7章: フィッティング（色項込み、画像ごとに毎回実施） ---
    good_zp_sample = clean & (stars["sn"] > 20)
    if np.sum(good_zp_sample) < 5:
        good_zp_sample = clean & (stars["sn"] > 5)
    zp_guess = float(np.median(
        np.asarray(stars["gmag"][good_zp_sample]) + 2.5 * np.log10(np.asarray(stars["s_e"][good_zp_sample]))
    ))
    sigma_guess = float(np.median(np.asarray(stars["sigma_local_e"][clean])))

    mag = np.asarray(stars["gmag"][clean])
    bp_rp_all = np.asarray(stars["bp_mag"][clean]) - np.asarray(stars["rp_mag"][clean])
    s_e_obs = np.asarray(stars["s_e"][clean])
    sn = np.asarray(stars["sn"][clean])

    fit = fit_sn_vs_magnitude(mag, bp_rp_all, s_e_obs, fp.n_pix, fp.n_bkg, zp_guess, sigma_guess)
    print("\n[7章] フィット結果")
    print(f"  m_zp={fit.m_zp:.4f}+/-{fit.m_zp_err:.4f}, a={fit.a:.4f}+/-{fit.a_err:.4f}, "
          f"sigma_local_e={fit.sigma_local_e:.4f}+/-{fit.sigma_local_e_err:.4f}, "
          f"reduced_chi2={fit.reduced_chi2:.3f}")

    # --- 2.3節: 安全装置（既知・未知いずれの場合も適用） ---
    # フィット自体が破綻している場合（NaN・使用星数不足）は、数値求解でクラッシュ
    # する前にここで検出し、限界等級はNaNのまま処理を継続する。
    print("\n[2.3節] 安全装置チェック")
    fit_params_finite = np.isfinite(fit.m_zp) and np.isfinite(fit.sigma_local_e)
    if not fit_params_finite:
        warn("safety", "フィットパラメータが数値的に破綻しました（NaN）。限界等級は算出できません。")
    elif fit.n_used_final < SAFETY_MIN_FIT_STARS:
        warn("safety", f"フィット使用星数（{fit.n_used_final}個）が少なすぎます"
                        f"（暫定最小値{SAFETY_MIN_FIT_STARS}）。結果の信頼性を要確認。")

    if fit_params_finite:
        m_sn3 = find_limiting_magnitude(fit, 3.0)
        m_sn5 = find_limiting_magnitude(fit, 5.0)
        print(f"\n[6章] 限界等級（基準色BP-RP={fit.color_ref:.3f}）: S/N=5 -> G={m_sn5:.3f}, S/N=3 -> G={m_sn3:.3f}")
    else:
        m_sn3 = m_sn5 = float("nan")
        print("\n[6章] 限界等級: フィット破綻のため算出せず（NaN）")

    if fit.fallback_used:
        warn("safety", "物理モデルフィットが収束せずフォールバックが使用されました。結果の信頼性を要確認。")
    if not (SAFETY_REDUCED_CHI2_RANGE[0] <= fit.reduced_chi2 <= SAFETY_REDUCED_CHI2_RANGE[1]):
        warn("safety", f"reduced chi^2={fit.reduced_chi2:.3f}が妥当範囲{SAFETY_REDUCED_CHI2_RANGE}外です。"
                        "ノイズモデルとデータが合っていない可能性があります。")
    if np.isfinite(m_sn5) and not (SAFETY_LIMITING_MAG_RANGE[0] <= m_sn5 <= SAFETY_LIMITING_MAG_RANGE[1]):
        warn("safety", f"限界等級(S/N=5)={m_sn5:.3f}が妥当範囲{SAFETY_LIMITING_MAG_RANGE}外です。")
    if not (SAFETY_COLOR_TERM_RANGE[0] <= fit.a <= SAFETY_COLOR_TERM_RANGE[1]):
        warn("safety", f"色項a={fit.a:.3f}が妥当範囲{SAFETY_COLOR_TERM_RANGE}外です。")
    if len(warns) == 0 or all(w.level != "safety" for w in warns):
        print("  異常なし。")

    # --- 6章: completeness評価 ---
    print("\n[6章] completeness評価")
    in_image_mask = np.asarray(stars["in_image"], dtype=bool)
    comp_result = evaluate_completeness(
        bkg_result.data_bkgsub, bkg_result.background_rms,
        x_corr[in_image_mask], y_corr[in_image_mask],
        np.asarray(stars["gmag"])[in_image_mask], fwhm_median,
    )
    detected_blind_full = np.zeros(len(stars), dtype=bool)
    detected_blind_full[in_image_mask] = comp_result.detected_blind
    stars["detected_blind"] = detected_blind_full
    print(f"  completeness 50%: G={comp_result.mag_50:.3f}, 90%: G={comp_result.mag_90:.3f}")

    # --- 色項の事後検証（3章） ---
    color_valid = np.isfinite(fit.bp_rp_used) & np.isfinite(fit.residuals)
    color_reg = linregress(fit.bp_rp_used[color_valid], fit.residuals[color_valid])

    # --- 9章: 出力 ---
    csv_out = out_dir / "stars.csv"
    stars.write(csv_out, format="csv", overwrite=True)

    summary = {
        "fits_file": fits_path.name,
        "known_condition": known_condition,
        "aperture_radius_px": aperture_radius_px,
        "effective_gain": effective_gain,
        "noise_scale": fp.noise_scale,
        "m_zp": fit.m_zp, "m_zp_err": fit.m_zp_err,
        "color_term_a": fit.a, "color_term_a_err": fit.a_err,
        "sigma_local_e": fit.sigma_local_e, "sigma_local_e_err": fit.sigma_local_e_err,
        "reduced_chi2": fit.reduced_chi2,
        "color_ref": fit.color_ref,
        "limiting_mag_sn5": m_sn5, "limiting_mag_sn3": m_sn3,
        "completeness_50": comp_result.mag_50, "completeness_90": comp_result.mag_90,
        "n_fit_used": fit.n_used_final, "n_fit_total": fit.n_total,
        "n_catalog": len(stars),
        "warnings": [f"[{w.level}] {w.message}" for w in warns],
    }

    summary_path = out_dir / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
    print(f"\n-> 出力: {_show_path(csv_out)}, {_show_path(summary_path)}")

    # --- 較正候補の保存（未知の条件・force_recalibrate時のみ） ---
    # calibration_store.jsonへは自動で反映しない。値の確認は必ず人間が行い、
    # 別コマンド（--promote-calibration）で明示的に承認してから登録する
    # （2026-09-26、ユーザー提案により追加）。
    if not known_condition:
        candidate_path = out_dir / "calibration_candidate.json"
        safety_count = sum(1 for w in warns if w.level == "safety")
        candidate = {
            "conditions": asdict(conditions),
            "values": {
                "aperture_radius_px": aperture_radius_px,
                "effective_gain_e_per_unit": effective_gain,
                "effective_gain_basis": GAIN_BASIS_STACK_TOTAL,
                "effective_gain_source": gain_method,
                "isolation_factor": cal["isolation_factor"],
                "background_box_size": cal["background_box_size"],
                "background_filter_size": cal["background_filter_size"],
                "edge_correction_slope_per_px": position_correction.slope,
                "edge_correction_intercept": position_correction.intercept,
                "blend_factor": cal["blend_factor"],
                "ruwe_threshold": cal["ruwe_threshold"],
                "saturation_candidate_peak_threshold": cal["saturation_candidate_peak_threshold"],
                "saturation_peak_ratio_threshold": cal["saturation_peak_ratio_threshold"],
                "fwhm_reference_px": fwhm_median,
                "gaia_mag_limit": cal["gaia_mag_limit"],
                "color_term_a": fit.a,
                "color_term_a_err": fit.a_err,
            },
            "calibrated_on": fits_path.name,
            "review_status": "PENDING_HUMAN_REVIEW",
            "n_safety_warnings": safety_count,
            "warnings": [f"[{w.level}] {w.message}" for w in warns],
            "fit_summary": {
                "m_zp": fit.m_zp, "reduced_chi2": fit.reduced_chi2,
                "limiting_mag_sn5": m_sn5, "n_fit_used": fit.n_used_final,
            },
        }
        with open(candidate_path, "w", encoding="utf-8") as f:
            json.dump(candidate, f, ensure_ascii=False, indent=2)
        print(f"-> 較正候補を保存（未承認、レビュー用）: {_show_path(candidate_path)}")
        if safety_count > 0:
            print(f"   [注意] このrunにはSAFETY警告が{safety_count}件あります。"
                  "承認前に必ず内容を確認してください。")
        print(f"   承認する場合: python src/pipeline.py --promote-calibration "
              f"\"{candidate_path}\" --yes")

    # 図（簡略版：S/N vs magnitude のみ。詳細診断図（残差vs等級・vs色等）は
    # run_stage3_limiting_magnitude.py が生成する sn_vs_mag.png を参照。
    # ファイル名を変えて、詳細診断図を上書きしないようにする。
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(mag, sn, s=4, alpha=0.15, color="gray")
    mm = np.linspace(mag.min(), mag.max(), 300)
    m_zp_eff = fit.m_zp_eff
    ax.plot(mm, sn_model(mm, m_zp_eff, fit.sigma_local_e, fp.n_pix, fp.n_bkg), color="C1", lw=2)
    ax.axhline(5, color="green", ls=":")
    ax.axhline(3, color="red", ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("Gaia G magnitude")
    ax.set_ylabel("S/N")
    ax.set_title(f"{fits_path.stem}"
                 + (" [KNOWN]" if known_condition else " [UNCALIBRATED]"))
    fig.tight_layout()
    fig.savefig(out_dir / "sn_vs_mag_pipeline_summary.png", dpi=150)
    plt.close(fig)

    return PipelineResult(
        fits_path=fits_path, out_dir=out_dir, known_condition=known_condition,
        conditions=conditions, calibration_entry=entry, warnings=warns, summary=summary,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="限界等級解析パイプライン 統合エントリーポイント")
    parser.add_argument("fits_path", nargs="?", default=None, help="解析対象のsolved FITSファイル")
    parser.add_argument("--raw-session-dir", default=None, help="lights/darks/flats/biasesを含む生データディレクトリ")
    parser.add_argument(
        "--force-recalibrate", action="store_true",
        help="観測条件がcalibration_store.jsonに一致しても較正ストアを使わず、"
             "このデータからaperture半径・実効ゲイン・画像端補正をフルに再導出する。"
             "同じ条件で意図的に再検証したいときに使う（例：低密度視野での独立検証観測）。",
    )
    parser.add_argument(
        "--promote-calibration", default=None, metavar="CANDIDATE_JSON",
        help="run_pipeline実行時に出力されるcalibration_candidate.jsonの内容を確認し、"
             "--yesと合わせて指定するとcalibration_store.jsonに正式登録する"
             "（自動昇格はしない、必ず人間が内容を確認してから使うこと）。",
    )
    parser.add_argument("--yes", action="store_true", help="--promote-calibrationと併用して実際に登録を実行する")
    args = parser.parse_args()

    if args.promote_calibration is not None:
        from calibration_store import ObservationConditions as _OC
        from calibration_store import load_store as _load_store
        from calibration_store import register_entry as _register_entry

        cand_path = Path(args.promote_calibration)
        with open(cand_path, encoding="utf-8") as f:
            candidate = json.load(f)

        print(f"較正候補: {cand_path}")
        print(f"観測条件: {candidate['conditions']}")
        print(f"較正元ファイル: {candidate['calibrated_on']}")
        print(f"SAFETY警告数: {candidate['n_safety_warnings']}")
        for w in candidate["warnings"]:
            print(f"  {w}")
        print("値:")
        for k, v in candidate["values"].items():
            print(f"  {k}: {v}")
        print(f"フィット概要: {candidate['fit_summary']}")

        if candidate["n_safety_warnings"] > 0:
            print("\n[注意] この候補にはSAFETY警告があります。内容をよく確認してから承認してください。")

        if not args.yes:
            print("\n--yes が指定されていないため、登録は行いません（プレビューのみ）。")
            print(f"登録する場合: python src/pipeline.py --promote-calibration \"{cand_path}\" --yes")
            sys.exit(0)

        store = _load_store()
        conditions_obj = _OC(**candidate["conditions"])
        _register_entry(
            store, conditions_obj, candidate["values"], candidate["calibrated_on"],
            notes=f"--promote-calibrationにより登録（候補ファイル: {cand_path.name}）",
        )
        print(f"\n-> calibration_store.jsonに登録しました。")
        sys.exit(0)

    if args.fits_path is None:
        candidates = sorted((PROJECT_ROOT / "data" / "solved").glob("*.fits"))
        if not candidates:
            print("data/solved/ にFITSファイルが見つかりません。")
            sys.exit(1)
        target = candidates[0]
    else:
        target = Path(args.fits_path)

    raw_dir = Path(args.raw_session_dir) if args.raw_session_dir else None
    if raw_dir is None:
        # 慣例的なフォルダ構成（13章）から推測を試みる
        guess = PROJECT_ROOT / "data" / "raw"
        if guess.exists():
            subdirs = [d for d in guess.iterdir() if d.is_dir()]
            if len(subdirs) == 1:
                raw_dir = subdirs[0]

    result = run_pipeline(target, raw_session_dir=raw_dir, force_recalibrate=args.force_recalibrate)
    print("\n" + "=" * 60)
    print(f"完了: known_condition={result.known_condition}, "
          f"warnings={len(result.warnings)}件")
