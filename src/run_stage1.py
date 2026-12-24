"""
1章（入力検証）・3章（Gaiaカタログ取得）の動作確認用スクリプト。

data/solved/ 以下のFITSファイルを対象に、
  1. 入力検証（ADCBITS・チャンネル数チェック）
  2. Gaia DR3カタログ取得
を実行し、結果をコンソールとoutputs/<ファイル名>/に出力する。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validation import validate_fits_input
from catalog import fetch_gaia_catalog

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOLVED_DIR = PROJECT_ROOT / "data" / "solved"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def main():
    fits_files = sorted(SOLVED_DIR.glob("*.fits"))
    if not fits_files:
        print(f"data/solved/ にFITSファイルが見つかりません: {SOLVED_DIR}")
        return

    for fits_path in fits_files:
        print("=" * 70)
        print(f"対象ファイル: {fits_path.name}")
        print("=" * 70)

        out_dir = OUTPUTS_DIR / fits_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        # --- 1章: 入力検証 ---
        print("\n[1章] 入力検証（ADCBITS・チャンネル数チェック）")
        result = validate_fits_input(str(fits_path))
        print(f"  ADCBITS = {result.header.get('ADCBITS')}")
        print(f"  NAXIS   = {result.header.get('NAXIS')}")
        print(f"  data shape = {result.data_shape}")
        if result.passed:
            print("  -> 判定: PASS（仕様書1章の必須チェックはすべて満たしています）")
        else:
            print("  -> 判定: FAIL")
            for e in result.errors:
                print(f"     - {e}")

        if result.warnings:
            print("  [警告]")
            for w in result.warnings:
                print(f"     * {w}")

        if not result.passed:
            print("\n  仕様書1章の必須チェックで不合格のため、このファイルの以降の処理はスキップします。")
            continue

        # --- 3章: Gaia DR3カタログ取得 ---
        print("\n[3章] Gaia DR3カタログ取得")
        try:
            table, geometry = fetch_gaia_catalog(result.header, mag_limit=19.0)
        except Exception as exc:  # noqa: BLE001
            print(f"  -> Gaiaクエリでエラーが発生しました: {exc}")
            continue

        print(f"  検索中心: RA={geometry.center.ra.deg:.6f} deg, "
              f"Dec={geometry.center.dec.deg:.6f} deg")
        print(f"  検索半径: {geometry.radius_deg:.4f} deg "
              f"({geometry.radius_deg * 60:.2f} arcmin)")
        print(f"  等級上限: G < 19.0")
        print(f"  取得件数: {len(table)} 天体")

        csv_path = out_dir / "gaia_catalog_raw.csv"
        table.write(csv_path, format="csv", overwrite=True)
        print(f"  -> カタログをCSV出力: {csv_path.relative_to(PROJECT_ROOT)}")

        if len(table) > 0:
            gmag = table["phot_g_mean_mag"]
            print(f"  Gmag range: {gmag.min():.2f} - {gmag.max():.2f}")
            print("  先頭5件:")
            for row in table[:5]:
                print(f"     source_id={row['source_id']}, "
                      f"ra={row['ra']:.5f}, dec={row['dec']:.5f}, "
                      f"G={row['phot_g_mean_mag']:.2f}, "
                      f"BP={row['phot_bp_mean_mag']}, RP={row['phot_rp_mean_mag']}, "
                      f"ruwe={row['ruwe']}")


if __name__ == "__main__":
    main()
