"""
2.2節：較正値の再利用戦略（ルックアップテーブル）。

観測条件（Gain・露出・ADCBITS・スタック枚数）をキーにした較正済み値の
ルックアップテーブルをJSONファイルとして管理する。

マッチング方針（初期実装、フェーズAの追加データで見直し予定）：
- GAIN, ADCBITS, STACKCNTは完全一致を要求する（センサーの応答特性・
  raw⇔stacked換算係数Kが本質的にこれらに依存するため）。
- EXPTIME（1フレームあたりの露出）は相対誤差5%以内を「十分近い」とみなす。
- CCD-TEMPは記録はするが、現時点ではマッチング条件に含めない
  （温度依存性の許容幅がまだ分かっていないため。既知の制限として明記）。

一致する条件が見つからない場合、この時点では「未較正」として扱い、
最も近い条件の値を暫定採用したり自動で補外したりはしない
（2.3節：未知の条件は現行の12.2〜12.4節の確認フローを維持する）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / "calibration_store.json"

EXPTIME_RELATIVE_TOLERANCE = 0.05


@dataclass
class ObservationConditions:
    gain: float
    adcbits: int
    stackcnt: int
    exptime_s: float
    ccd_temp_c: float | None = None

    @classmethod
    def from_header(cls, header) -> "ObservationConditions":
        return cls(
            gain=float(header["GAIN"]),
            adcbits=int(header["ADCBITS"]),
            stackcnt=int(header.get("STACKCNT", 1)),
            exptime_s=float(header["EXPTIME"]),
            ccd_temp_c=float(header["CCD-TEMP"]) if header.get("CCD-TEMP") is not None else None,
        )


@dataclass
class CalibrationEntry:
    conditions: ObservationConditions
    values: dict
    calibrated_on: str
    calibrated_date: str
    notes: str = ""


@dataclass
class CalibrationStore:
    entries: list[CalibrationEntry] = field(default_factory=list)


def load_store(path: Path = DEFAULT_STORE_PATH) -> CalibrationStore:
    path = Path(path)
    if not path.exists():
        return CalibrationStore(entries=[])
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    entries = [
        CalibrationEntry(
            conditions=ObservationConditions(**e["conditions"]),
            values=e["values"],
            calibrated_on=e["calibrated_on"],
            calibrated_date=e["calibrated_date"],
            notes=e.get("notes", ""),
        )
        for e in raw.get("entries", [])
    ]
    return CalibrationStore(entries=entries)


def save_store(store: CalibrationStore, path: Path = DEFAULT_STORE_PATH) -> None:
    path = Path(path)
    raw = {
        "entries": [
            {
                "conditions": asdict(e.conditions),
                "values": e.values,
                "calibrated_on": e.calibrated_on,
                "calibrated_date": e.calibrated_date,
                "notes": e.notes,
            }
            for e in store.entries
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)


def find_matching_entry(
    conditions: ObservationConditions, store: CalibrationStore
) -> CalibrationEntry | None:
    """完全一致（GAIN, ADCBITS, STACKCNT）+ EXPTIMEの近似一致で較正エントリを探す。"""
    for e in store.entries:
        c = e.conditions
        if c.gain != conditions.gain:
            continue
        if c.adcbits != conditions.adcbits:
            continue
        if c.stackcnt != conditions.stackcnt:
            continue
        if c.exptime_s == 0:
            continue
        rel_diff = abs(c.exptime_s - conditions.exptime_s) / c.exptime_s
        if rel_diff > EXPTIME_RELATIVE_TOLERANCE:
            continue
        return e
    return None


def register_entry(
    store: CalibrationStore,
    conditions: ObservationConditions,
    values: dict,
    calibrated_on: str,
    notes: str = "",
    path: Path = DEFAULT_STORE_PATH,
) -> None:
    """新しい較正条件をルックアップテーブルに登録する（当面は人間が判断して呼び出す）。"""
    entry = CalibrationEntry(
        conditions=conditions,
        values=values,
        calibrated_on=calibrated_on,
        calibrated_date=date.today().isoformat(),
        notes=notes,
    )
    store.entries.append(entry)
    save_store(store, path)
