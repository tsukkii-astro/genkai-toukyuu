"""配布用の zip を作る。

先に build_exe.ps1 で dist/genkai-toukyuu.exe を作っておくこと。
exe に実際に入っている部品を調べ、そのライセンス文を集めて一緒に入れる。

使い方: python tools/make_release.py v0.1.0
"""

from __future__ import annotations

import re
import sys
import zipfile
from importlib import metadata
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "dist" / "genkai-toukyuu.exe"
LICENSE_NAME = re.compile(r"(licen[cs]e|copying|notice|copyright)", re.I)
LINE = "=" * 78


def bundled_distributions(exe: Path) -> list[str]:
    """exe の中のモジュール名から、入っているパッケージの一覧を作る。"""
    reader = CArchiveReader(str(exe))
    tops: set[str] = set()
    for name, entry in reader.toc.items():
        if entry[4] == "z":
            tops |= {m.split(".")[0] for m in reader.open_embedded_archive(name).toc}
        else:
            tops.add(re.split(r"[\\/]", name)[0].split(".")[0])
    owners = metadata.packages_distributions()
    return sorted({d for t in tops for d in owners.get(t, [])}, key=str.lower)


def license_texts(dist: str) -> list[tuple[str, str]]:
    found = []
    for f in metadata.files(dist) or []:
        if LICENSE_NAME.search(f.name) and f.suffix.lower() not in (".py", ".pyc", ".pyi"):
            path = Path(f.locate())
            if path.is_file():
                found.append((f.name, path.read_text(encoding="utf-8", errors="replace").strip()))
    return found


def build_notices(exe: Path) -> tuple[str, int]:
    parts = [
        "genkai-toukyuu.exe に入っている、ほかの人が作った部品のライセンス文です。",
        "このプログラム自体のライセンスは LICENSE.md にあります。",
        "",
    ]
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    parts += [LINE, f"Python {sys.version.split()[0]}(OpenSSL、Tcl/Tk などを含む)", LINE,
              python_license.read_text(encoding="utf-8", errors="replace").strip(), ""]
    dists = bundled_distributions(exe)
    missing = []
    for d in dists:
        texts = license_texts(d)
        if not texts:
            missing.append(d)
        for name, text in texts:
            parts += [LINE, f"{d} {metadata.version(d)} / {name}", LINE, text, ""]
    if missing:
        raise SystemExit(f"ライセンス文が見つからない部品: {missing}")
    return "\n".join(parts), len(dists)


def main() -> None:
    if len(sys.argv) != 2 or not re.fullmatch(r"v\d+\.\d+\.\d+", sys.argv[1]):
        raise SystemExit("使い方: python tools/make_release.py v0.1.0")
    text, n = build_notices(EXE)
    notices = ROOT / "dist" / "THIRD_PARTY_LICENSES.txt"
    notices.write_text(text, encoding="utf-8")
    out = ROOT / "dist" / f"genkai-toukyuu-{sys.argv[1]}-windows.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in (EXE, notices, ROOT / "LICENSE.md", ROOT / "GUI利用ガイド.md", ROOT / "calibration_store.json"):
            z.write(p, f"genkai-toukyuu/{p.name}")
    print(f"部品 {n}個のライセンス文を入れた: {out}({out.stat().st_size / 1e6:.0f}MB)")


if __name__ == "__main__":
    main()
