"""
同じ視野の複数条件（9/11の9セット）を、同じ手順でまとめて測る。

- 較正ストアの値は使わず、実効ゲイン（K）・画像端補正は画像ごとに求める。
- aperture半径は2通り: fix3（3.0pxに固定。条件間の比較用）と auto（画像ごとに自動）。
- 結果は outputs/<出力名>/<モード>/<セット名>/ に保存する。

使い方:
  python src/run_multi_condition.py --solved DIR --sessions DIR --out 出力名
      --catalog gaia_catalog_raw.csv --modes fix3 auto --jobs 4 [セット名 ...]
  sessions/<セット名>/ に lights, darks, flats, biases を置いておく。
"""

from __future__ import annotations

import argparse
import contextlib
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIXED_APERTURE_PX = 3.0


def run_one(solved: Path, session: Path, out_dir: Path, catalog: Path | None, mode: str) -> tuple[str, float]:
    import numpy as np

    import pipeline

    if mode == "fix3":
        pipeline.CURVE_OF_GROWTH_RADII = np.array([FIXED_APERTURE_PX])
    out_dir.mkdir(parents=True, exist_ok=True)
    if catalog is not None:  # 同じ視野なので、取得済みのGaia星表を使い回す
        shutil.copyfile(catalog, out_dir / "gaia_catalog_raw.csv")
    t0 = time.time()
    with open(out_dir / "log.txt", "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        r = pipeline.run_pipeline(solved, raw_session_dir=session, force_recalibrate=True, out_dir=out_dir)
    s = r.summary
    return (f"{mode:5s} {solved.stem:26s} S/N5={s['limiting_mag_sn5']:.3f} S/N3={s['limiting_mag_sn3']:.3f} "
            f"r={s['aperture_radius_px']} gain={s['effective_gain']:.1f} zp={s['m_zp']:.3f} a={s['color_term_a']:.3f} "
            f"sig={s['sigma_local_e']:.1f} chi2={s['reduced_chi2']:.3f} n={s['n_fit_used']}/{s['n_fit_total']}"), time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solved", type=Path, required=True)
    p.add_argument("--sessions", type=Path, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--catalog", type=Path)
    p.add_argument("--modes", nargs="+", default=["fix3", "auto"], choices=["fix3", "auto"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("sets", nargs="*")
    a = p.parse_args()
    root = Path(__file__).resolve().parent.parent / "outputs" / a.out
    sets = a.sets or sorted(d.name for d in a.sessions.iterdir() if d.is_dir())
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as ex:
        futs = {ex.submit(run_one, a.solved / f"{s}.fits", a.sessions / s, root / m / s, a.catalog, m): (m, s)
                for m in a.modes for s in sets}
        for f in as_completed(futs):
            try:
                line, sec = f.result()
                print(f"{line} [{sec:.0f}s]", flush=True)
            except Exception as exc:
                print(f"失敗 {futs[f]}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
