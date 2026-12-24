"""
実効ゲインに STACKCNT が反映されているかの検算（2026-12-24の修正）。

電子数が分かっている人工の星を15枚作り、平均・合計それぞれでスタックして、
total_gain_from_frame_ratio で求めた S_e が「15枚の合計電子数」に、
ショットノイズの分散が S_e に一致することを確かめる。

実行: python tests/test_stack_gain.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gain_calibration import (  # noqa: E402
    GAIN_BASIS_STACK_TOTAL,
    header_based_total_gain,
    stored_gain_to_total,
    total_gain_from_frame_ratio,
)

N, E_PER_ADU, E_PER_FRAME = 15, 0.00912, 1000.0


def _check(name, got, want, rel):
    assert abs(got / want - 1) < rel, f"{name}: {got} != {want}"
    print(f"OK {name}: {got:.4g}（期待値 {want:.4g}）")


def test_electrons_and_shot_noise():
    rng = np.random.default_rng(0)
    frames_adu = rng.poisson(E_PER_FRAME, size=(20000, N)) / E_PER_ADU  # 星2万個 × 15枚
    for label, stacked in (("平均", frames_adu.mean(axis=1) / 65535), ("合計", frames_adu.sum(axis=1) / 65535)):
        k = np.median(frames_adu.mean(axis=1) / stacked)
        s_e = stacked * total_gain_from_frame_ratio(E_PER_ADU, k, N)
        _check(f"{label}スタックの合計電子数", s_e.mean(), N * E_PER_FRAME, 0.005)
        _check(f"{label}スタックの分散=S_e", s_e.var(), s_e.mean(), 0.05)


def test_old_store_value_is_scaled():
    gain, old = stored_gain_to_total({"effective_gain_e_per_unit": 594.7626}, N)
    assert old
    _check("古いストア値（1枚分）", gain, 594.7626 * N, 1e-9)
    gain, old = stored_gain_to_total(
        {"effective_gain_e_per_unit": 8921.439, "effective_gain_basis": GAIN_BASIS_STACK_TOTAL}, N)
    assert not old
    _check("新しいストア値（二重に掛けない）", gain, 8921.439, 1e-9)


def test_header_based():
    _check("ヘッダーからの近似", header_based_total_gain({"EGAINSAV": E_PER_ADU}, N), 8921.439, 0.01)
    _check("EGAINSAVがない場合", header_based_total_gain({"CVF": 0.1459}, N), 8921.439, 0.01)


if __name__ == "__main__":
    test_electrons_and_shot_noise()
    test_old_store_value_is_scaled()
    test_header_based()
    print("すべて合格")
