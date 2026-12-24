"""
入力データの検証（設計仕様書 1章）

実装済みのチェック：
  1. ADCBITSが12でない場合は除外・警告
  2. NAXIS=3、またはデータのチャンネル数が1でない場合は除外・警告
  5. IMAGETYPが'Light'以外でも自動的に除外はせず、警告として記録した上で、
     WCS解の成否・信頼度（log odds）や画素統計（星状点源の有無）など、
     内容に基づく判定材料を提示する（最終判断は自動化しない）

  3. キャリブレーションフレーム（Bias/Flat/Dark）の撮影日をLightフレームの
     DATE-OBSと比較し、暦日ベースでずれていれば自動続行せず確認を要求する

未実装（別スコープ）：
  6. フラットのGain/Exposure不一致は仕様上「問題として扱わない」ため、
     チェック自体を実装しない（意図的な運用のため）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


@dataclass
class ContentEvidence:
    """IMAGETYPがLight以外だった場合に、内容に基づく判定材料としてまとめる情報。"""

    wcs_present: bool
    wcs_log_odds: float | None
    point_source_pixel_count: int
    point_source_threshold_sigma: float = 8.0


class InputValidationError(RuntimeError):
    """1章の入力データ検証に不合格だったことを表す専用例外。
    GUI等の呼び出し側が、生のトレースバックではなくこのメッセージ（不合格理由を含む）を
    そのままユーザーに提示できるようにするために区別している。"""


@dataclass
class ValidationResult:
    path: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    header: fits.Header | None = None
    data_shape: tuple | None = None
    content_evidence: ContentEvidence | None = None


def _extract_astrometry_log_odds(header: fits.Header) -> float | None:
    """Astrometry.netがCOMMENTカードに残す 'log odds: <値>' を抽出する。"""
    comments = header.get("COMMENT")
    if comments is None:
        return None
    for line in comments:
        m = re.search(r"log odds:\s*([-\d.eE+]+)", str(line))
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def _count_point_source_pixels(data: np.ndarray, n_sigma: float) -> int:
    """
    ロバストな背景統計（中央値・MAD）を基準に、n_sigma以上明るい画素数を数える。
    星状点源が存在するかどうかの簡易的な目安として用いる
    （厳密な検出ではなく、1章の入力検証段階での参考情報）。
    """
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    robust_std = 1.4826 * mad
    if robust_std == 0:
        return 0
    threshold = median + n_sigma * robust_std
    return int(np.sum(data > threshold))


def _gather_content_evidence(header: fits.Header, data: np.ndarray | None) -> ContentEvidence:
    wcs_present = False
    try:
        wcs = WCS(header)
        wcs_present = wcs.has_celestial
    except Exception:
        wcs_present = False

    log_odds = _extract_astrometry_log_odds(header)

    point_source_count = 0
    if data is not None and data.ndim == 2:
        point_source_count = _count_point_source_pixels(data, n_sigma=8.0)

    return ContentEvidence(
        wcs_present=wcs_present,
        wcs_log_odds=log_odds,
        point_source_pixel_count=point_source_count,
    )


@dataclass
class CalibrationDateCheckResult:
    light_date_obs: datetime
    mismatches: list[str] = field(default_factory=list)  # 暦日が異なるものの説明
    time_gaps: dict = field(default_factory=dict)  # 種別 -> Lightとの時間差(時間)
    requires_confirmation: bool = False


def _read_date_obs(path: Path) -> datetime | None:
    header = fits.getheader(path)
    date_obs = header.get("DATE-OBS")
    if date_obs is None:
        return None
    try:
        return datetime.fromisoformat(date_obs)
    except ValueError:
        return None


def check_calibration_frame_dates(
    light_dir: Path, dark_dir: Path | None, flat_dir: Path | None, bias_dir: Path | None,
) -> CalibrationDateCheckResult:
    """
    仕様書1章項目3：Lightフレームの`DATE-OBS`を基準とし、使用するBias/Flat/Dark
    それぞれの`DATE-OBS`と比較する。暦日（年月日）が異なるマスターフレームが
    あれば、その内容（どのフレームが・どれだけ日付がずれているか）を
    requires_confirmation=Trueとして提示し、自動的に続行しない
    （実際の確認フェーズの実装はパイプライン側で、この結果を見て行う）。
    """
    light_files = sorted(Path(light_dir).glob("*.fits"))
    if not light_files:
        raise FileNotFoundError(f"Lightフレームが見つかりません: {light_dir}")
    light_date = _read_date_obs(light_files[0])
    if light_date is None:
        raise ValueError(f"LightフレームにDATE-OBSがありません: {light_files[0]}")

    result = CalibrationDateCheckResult(light_date_obs=light_date)

    for label, d in [("Dark", dark_dir), ("Flat", flat_dir), ("Bias", bias_dir)]:
        if d is None:
            continue
        cal_files = sorted(Path(d).glob("*.fits"))
        if not cal_files:
            continue
        cal_date = _read_date_obs(cal_files[0])
        if cal_date is None:
            continue
        gap_hours = (cal_date - light_date).total_seconds() / 3600.0
        result.time_gaps[label] = gap_hours
        if cal_date.date() != light_date.date():
            result.mismatches.append(
                f"{label}フレーム（{cal_date.date()}）がLightフレーム（{light_date.date()}）と"
                f"暦日で異なります（差: {gap_hours:+.1f}時間）。"
            )

    result.requires_confirmation = len(result.mismatches) > 0
    return result


def validate_fits_input(path: str) -> ValidationResult:
    """仕様書1章のチェック（ADCBITS, チャンネル数, IMAGETYPの内容ベース判定）を行う。"""
    errors: list[str] = []
    warnings: list[str] = []

    # FITSとして開けない（FITSファイルではない・破損している等）場合も、
    # 例外を外に投げるのではなく1章の検証エラーとして統一的に扱う
    # （GUI等の呼び出し側で、生の例外ではなく分かりやすい理由を提示するため）。
    try:
        with fits.open(path) as hdul:
            header = hdul[0].header
            data = hdul[0].data
    except OSError as exc:
        errors.append(
            f"FITSファイルとして開けませんでした（{exc}）。"
            "選択したファイルがFITS形式でないか、ファイルが破損している可能性があります。"
        )
        return ValidationResult(path=path, passed=False, errors=errors, warnings=warnings, header=None)

    # --- 1. ADCBITSチェック（自動除外） ---
    adcbits = header.get("ADCBITS")
    if adcbits is None:
        errors.append("ADCBITSキーがヘッダーに存在しません。")
    elif adcbits != 12:
        errors.append(
            f"ADCBITS={adcbits} です（期待値: 12）。"
            "カメラ本来の12bitではないモードで撮影された疑いがあるため除外対象です。"
        )

    # --- 2. チャンネル数チェック（自動除外） ---
    naxis = header.get("NAXIS")
    if naxis == 3:
        errors.append(
            "NAXIS=3 です。モノクロ1chのはずが3ch（RGB的構造）になっている疑いがあるため除外対象です。"
        )
    elif naxis not in (2, 3):
        errors.append(f"NAXIS={naxis} は想定外の値です。")

    if data is not None:
        if data.ndim == 3:
            n_channels = data.shape[0]
            if n_channels != 1:
                errors.append(
                    f"データ次元数が{data.ndim}軸、チャンネル数={n_channels}であり、1chではありません。"
                )
        elif data.ndim != 2:
            errors.append(f"データ次元数が想定外です（ndim={data.ndim}）。")

    # --- 5. IMAGETYPチェック（自動除外はしない。警告＋内容ベース判定材料の提示） ---
    content_evidence: ContentEvidence | None = None
    imagetyp = header.get("IMAGETYP")
    if imagetyp is not None and str(imagetyp).strip().lower() != "light":
        content_evidence = _gather_content_evidence(header, data)
        warnings.append(
            f"IMAGETYP='{imagetyp}' であり 'Light' ではありません。SharpCap側のフレーム種別"
            "選択切り替え忘れの可能性があるため自動除外はしていません。"
            f"WCS解: {'成功' if content_evidence.wcs_present else '失敗/不在'}"
            + (f"（log odds={content_evidence.wcs_log_odds:.1f}）" if content_evidence.wcs_log_odds is not None else "")
            + f"、{content_evidence.point_source_threshold_sigma:.0f}σ超の画素数="
            f"{content_evidence.point_source_pixel_count}。"
        )

    passed = len(errors) == 0

    return ValidationResult(
        path=path,
        passed=passed,
        errors=errors,
        warnings=warnings,
        header=header,
        data_shape=None if data is None else data.shape,
        content_evidence=content_evidence,
    )
