"""Siril で Mono_Preprocessing と同じ手順を実行する(班のスクリプトと同じ設定)。
python preprocess.py masters            … dark/flat/bias の合成
python preprocess.py lights SET [SET..] … 指定セットの補正・位置合わせ・合成・位置決定"""
import subprocess, sys, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = Path.cwd()  # raw/<セット名>/*.fits を置いた作業フォルダで実行する
RAW, WORK, MAST, OUT = BASE / "raw", BASE / "work", BASE / "masters", BASE / "stacked"
for d in (WORK, MAST, OUT): d.mkdir(exist_ok=True)
SIRIL = r"C:\Program Files\Siril\bin\siril-cli.exe"
# light -> (dark, flat, flat用bias)  較正の組み合わせ_v2.csv の9/11の行
G450 = ("flat-77ms-450-4", "bias-0.01ms-450")
CAL = {**{s: ("dark-1000ms-450-2_4", *G450) for s in ("1000ms-450-2", "1000ms-450-2_2", "1000ms-450-2_3", "1000ms-450-2_4")},
       **{s: ("dark-1100ms-450-2_3", *G450) for s in ("1100ms-450-2", "1100ms-450-2_2", "1100ms-450-2_3")},
       "900ms-400-2": ("dark-900ms-400-2", "flat-254ms-400-3", "bias-0.01ms-400"),
       "900ms-500-2": ("dark-900ms-500-2", "flat-79ms-500-3", "bias-0.01ms-450")}

M = lambda n: n.replace(".", "p")
def run(name, body, threads=4):
    ssf = BASE / f"{name}.ssf"
    ssf.write_text(f"requires 1.3.4\nsetcpu {threads}\nsetmem 0.3\n" + body, encoding="utf-8")
    p = subprocess.run([SIRIL, "-s", str(ssf), "-d", str(BASE)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    (BASE / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    keep = [l for l in (p.stdout + p.stderr).splitlines()
            if any(k in l for k in ("rror", "ailed", "Integration of", "Pixel rejection", "otal: ", "solved", "Resolution", "Focal", "center", "SUCCESS"))]
    print(f"== {name} rc={p.returncode}\n" + "\n".join(keep[-14:]), flush=True)
    return p.returncode

def stack_simple(s):
    w = WORK / s; shutil.rmtree(w, ignore_errors=True); w.mkdir()
    return run("m_" + s, f'cd raw/{s}\nconvert f -out=../../work/{s}\ncd ../../work/{s}\n'
                         f'stack f rej 3 3 -nonorm -out=../../masters/{M(s)}\n')

def stack_flat(s, b):
    w = WORK / s; shutil.rmtree(w, ignore_errors=True); w.mkdir()
    return run("m_" + s, f'cd raw/{s}\nconvert f -out=../../work/{s}\ncd ../../work/{s}\n'
                         f'calibrate f -bias=../../masters/{M(b)}\nstack pp_f rej 3 3 -norm=mul -out=../../masters/{M(s)}\n')

def lights(s):
    d, f, _ = CAL[s]; w = WORK / ("L_" + s); shutil.rmtree(w, ignore_errors=True); w.mkdir()
    rc = run("l_" + s, f'cd raw/{s}\nconvert light -out=../../work/L_{s}\ncd ../../work/L_{s}\n'
             f'calibrate light -dark=../../masters/{d} -flat=../../masters/{f} -cc=dark\nregister pp_light\n'
             f'stack r_pp_light rej 3 3 -norm=addscale -output_norm -32b -out=result\n'
             f'load result\nmirrorx -bottomup\nsave ../../stacked/{s}\n')
    shutil.rmtree(w, ignore_errors=True)   # 自分で作った中間ファイルだけ消す
    return rc

if __name__ == "__main__":
    if sys.argv[1] == "flats":
        with ThreadPoolExecutor(3) as ex: list(ex.map(lambda t: stack_flat(*t), sorted({c[1:] for c in CAL.values()})))
    elif sys.argv[1] == "masters":
        cal = list(CAL.values())
        with ThreadPoolExecutor(3) as ex: list(ex.map(stack_simple, sorted({c[0] for c in cal} | {c[2] for c in cal})))
        with ThreadPoolExecutor(3) as ex: list(ex.map(lambda t: stack_flat(*t), sorted({c[1:] for c in cal})))
    else:
        with ThreadPoolExecutor(3) as ex: list(ex.map(lights, sys.argv[2:]))
