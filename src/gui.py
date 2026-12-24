"""
フェーズD（GUI・exe化）プロトタイプ。仕様書2.4節に基づく最小構成のGUI。

対象：AstroKIT内で同一機材（Apollo-M MAX＋同一望遠鏡）を使うメンバー向け。
他機材向けの設定画面（instrument onboarding）は意図的に作らない。

設計上の注意（2.4節）：
- calibration_store.jsonはexeに埋め込まず、外部ファイル（共有フォルダ想定）
  として参照する。パスはgui_settings.json（exe/スクリプトと同じフォルダ）に
  保存し、次回起動時に復元する。
- GUIから--force-recalibrate相当の再較正は呼べるが、較正ストアへの昇格
  （--promote-calibration相当）はGUIの通常操作には含めない。承認は
  引き続きコマンドライン（開発者によるレビュー付き実行）に限定する。
- 現在較正済みの観測条件の範囲をGUI上に明記し、未検証条件での実行時は
  警告する。
"""

from __future__ import annotations

import json
import os
import platform
import queue
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

# exe化（PyInstaller）時はsys.executableの場所、スクリプト実行時はプロジェクト
# ルートを「アプリのホームディレクトリ」とする。出力・設定ファイルはここを基準に置く
# （PyInstaller onefileの一時展開先(__file__の場所)を基準にしないための対応）。
if getattr(sys, "frozen", False):
    APP_DIR = Path(sys.executable).resolve().parent
else:
    APP_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))

from astropy.io import fits as astropy_fits  # noqa: E402
from calibration_store import load_store  # noqa: E402
from catalog import GaiaQueryError  # noqa: E402
from pipeline import run_pipeline  # noqa: E402
from validation import InputValidationError  # noqa: E402

SETTINGS_PATH = APP_DIR / "gui_settings.json"
LOGS_DIR = APP_DIR / "logs"

# GUIのバージョン。担当者間でのやり取り（診断レポート等）で「どの版で起きたか」を
# 区別できるように、機能追加のたびに更新する。
APP_VERSION = "1.1.0"

# 開発担当者の連絡先（GUI利用ガイド・エラーメッセージから共通で参照する）。
# 呼び出し側で「開発担当者（{DEVELOPER_CONTACT}）」のように括弧を付けて使うため、
# ここでは括弧なしの「名前、連絡先」の形式にしている。
DEVELOPER_CONTACT = "tsukkii、GitHubのIssueまたはnoteのコメント"

# 他メンバー向けの簡単な使い方ガイド。exe化時に外部ファイルへの依存を持たせない
# ため、テキストとしてここに埋め込む（同内容の詳しい版はプロジェクト直下の
# 「GUI利用ガイド.md」にも置いている）。
HELP_TEXT = f"""限界等級解析パイプライン 使い方ガイド

■ 1. どのファイルを選べばよいか
・「解析対象FITSファイル」欄には、プレートソルブ済み（座標解決済み）の
  FITSファイルを選んでください。ファイル名や保存フォルダに「solved」と
  付いていることが多いです。座標解決前の生データを選ぶと正しく解析できません。
・「生データフォルダ」欄には、lights/darks/flats/biases が入っている
  フォルダを指定してください。空欄でも動きますが、明るさの換算と
  ホットピクセルの確認ができず、結果の信頼性が下がります。
・「較正ストア」欄は、基本的に初期値のまま触らないでください。
・「強制再較正モード」は、今はチェックを入れて使ってください。保存済みの
  較正値（1000ms・Gain 450・15枚）の画像端の補正が疑わしいためです。
  チェックを入れると、画像ごとに値を求め直します（時間がかかります）。

■ 2. 結果の数字の読み方
「解析実行」を押すと数分かかります。完了すると「結果」欄に表示されます。

・条件判定：「既知条件」は過去に検証済みの設定で解析されたことを示します。
  「未検証条件」の場合はまだ十分に検証されていない撮影条件です。
  未検証条件が出た場合は、結果を鵜呑みにせず開発担当者（{DEVELOPER_CONTACT}）に
  相談してください。

・限界等級（S/N=5, S/N=3）：この画像でどれくらい暗い星まで検出できて
  いるかの目安です。数字が大きいほど暗い星まで写っています。
  通常はS/N=5の値を主な指標として見てください。

・基準色／色項a：限界等級を計算する際の基準にした星の色に関する
  専門的な指標です。通常は気にしなくて構いません。

・警告：処理中に検出された注意事項の件数です。「safety」という種類の
  警告が1件でもある場合は要注意です（下記3.参照）。

■ 3. おかしいと思ったら
以下のような場合は、結果をそのまま使わず開発担当者（{DEVELOPER_CONTACT}）に
確認してください。
・「結果」欄にエラーメッセージが表示された
・「条件判定」が「未検証条件」と表示された
・警告に「safety」（安全装置）が含まれている
・限界等級の数字が、いつもと比べて明らかにおかしい

おかしいと思ったら、「診断レポートを保存」ボタンを押してください（実行の
前後を問わずいつでも押せます）。実行ログ全文・入力FITSファイルのヘッダー
情報（画像データそのものは含みません）・使用した較正ストアの内容・アプリの
バージョンやOS情報が1つのファイルにまとまります（自動送信はされません）。
GitHubのIssueは誰でも読めます。貼る前に中身を見て、個人の情報や
見せたくないフォルダ名がないか確認してください。

■ 4. 出力ファイルについて
「出力フォルダを開く」ボタンで、解析結果が保存されたフォルダが開きます。
・stars.csv：解析した全ての星の一覧（詳細データ）
・summary.txt：結果のまとめ（テキスト形式）
・sn_vs_mag_pipeline_summary.png：グラフ（明るさとノイズの関係）

なお、実行するたびに（成功・失敗を問わず）実行ログがアプリと同じフォルダの
logsフォルダに自動的に保存されます。特に操作は不要です。

より詳しい説明は、プロジェクトフォルダ内の「GUI利用ガイド.md」も参照してください。
"""


def load_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_settings(settings: dict) -> None:
    try:
        SETTINGS_PATH.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _get_icon_path() -> Path | None:
    """ウィンドウアイコン（望遠鏡・星・月モチーフ）のファイルパスを返す。
    見つからない場合はNone（アイコン未設定のまま動作させ、GUI自体は落とさない）。"""
    if getattr(sys, "frozen", False):
        # PyInstaller onefileの展開先（--add-dataでバンドルしたファイルの置き場所）。
        base = Path(getattr(sys, "_MEIPASS", APP_DIR))
        candidate = base / "app_icon.ico"
    else:
        candidate = Path(__file__).resolve().parent.parent / "assets" / "app_icon.ico"
    return candidate if candidate.exists() else None


def _get_runtime_info() -> str:
    """診断レポート用：exe版かスクリプト実行かと、exeのビルド日時（の代替情報）を返す。

    PyInstallerのビルドプロセス自体にバージョン埋め込みの仕組みを追加すると
    ビルドスクリプトが複雑になるため、より簡便な代替として「exeファイル自体の
    最終更新日時」（＝PyInstallerがexeを書き出した時刻とほぼ一致する）を使う。
    """
    if getattr(sys, "frozen", False):
        try:
            build_time = datetime.fromtimestamp(Path(sys.executable).stat().st_mtime)
            return f"exe版（ビルド日時の目安: {build_time.strftime('%Y-%m-%d %H:%M:%S')}）"
        except OSError:
            return "exe版（ビルド日時取得失敗）"
    return "スクリプト実行（開発版）"


def format_conditions_summary(store_path: Path) -> str:
    store = load_store(store_path)
    if not store.entries:
        return "較正済み条件: なし（未登録の較正ストア、またはパス未設定）"
    parts = []
    for e in store.entries:
        c = e.conditions
        parts.append(f"GAIN={c.gain}, ADCBITS={c.adcbits}, STACKCNT={c.stackcnt}, EXPTIME={c.exptime_s}s")
    return "較正済み条件（" + str(len(parts)) + "件）: " + "；".join(parts)


def _enable_windows_dpi_awareness():
    """高DPIディスプレイでのぼやけ・レイアウト崩れを防ぐ（Windows専用）。
    Tk()生成より前に呼ぶ必要がある。失敗しても致命的ではないので握りつぶす。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
    except Exception:
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _open_path(path: Path) -> None:
    """フォルダやファイルを、OSの標準の方法で開く。"""
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=False)


def _hide_home(text: str) -> str:
    """ホームフォルダ（PCのユーザー名を含む）を ~ に置き換える。"""
    home = str(Path.home())
    for form in (home.replace("\\", "\\\\"), home, home.replace("\\", "/")):
        text = text.replace(form, "~")
    return text


def _classify_error(exc: Exception) -> tuple[str, str]:
    """例外を分類し、(ユーザー向けメッセージ, ダイアログタイトル)を返す。

    他機材の担当者にも配布するGUIであるため、Pythonの生のトレースバックを
    そのまま見せるのではなく、「次に何をすればよいか」が伝わることを優先する。
    詳細なトレースバックは常に実行ログ欄に残すので、原因調査が必要な場合は
    そちらを参照すればよい（ここでは分類のための深追いはしない）。
    """
    if isinstance(exc, GaiaQueryError):
        return (
            "Gaia星表（Gaia DR3）への問い合わせに失敗しました。\n\n"
            "考えられる原因:\n"
            "・このPCがインターネットに接続されていない\n"
            "・ネットワークが不安定、またはGaiaアーカイブ側が一時的に混雑している\n\n"
            "インターネット接続を確認し、しばらく待ってから「解析実行」をやり直してください。\n"
            "（技術的な詳細は実行ログ欄をご確認ください）",
            "ネットワークエラー",
        )
    if isinstance(exc, InputValidationError):
        return (
            f"選択したFITSファイルは解析できません。\n\n{exc}\n\n"
            "別のファイルを選び直すか、このファイルの撮影条件に心当たりがない場合は"
            f"開発担当者（{DEVELOPER_CONTACT}）に確認してください。",
            "入力ファイルエラー",
        )
    if isinstance(exc, (FileNotFoundError, OSError)):
        return (
            f"ファイルの読み込みに失敗しました。\n\n{type(exc).__name__}: {exc}\n\n"
            "ファイルが正しいFITSファイルか、移動・削除されていないかを確認してください。",
            "ファイルエラー",
        )
    return (
        "解析中に予期しないエラーが発生しました。\n\n"
        f"{type(exc).__name__}: {exc}\n\n"
        "実行ログ欄に詳細な記録が残っています。解決しない場合は、ログの内容を添えて"
        f"開発担当者（{DEVELOPER_CONTACT}）に連絡してください。",
        "エラー",
    )


class QueueWriter:
    """別スレッド（run_pipeline実行中）のprint出力をGUIスレッドに安全に受け渡す。"""

    def __init__(self, q: queue.Queue):
        self.q = q

    def write(self, s):
        if s:
            self.q.put({"type": "log", "text": s})

    def flush(self):
        pass


class App:
    INSTRUMENT_LABEL = "対象機材: Apollo-M MAX（AstroKIT共通機材固定・他機材非対応）"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("限界等級解析パイプライン")
        icon_path = _get_icon_path()
        if icon_path is not None:
            try:
                self.root.iconbitmap(str(icon_path))
            except tk.TclError:
                pass  # アイコン設定に失敗してもGUI自体は動作させる
        self.settings = load_settings()
        self.log_queue: queue.Queue = queue.Queue()
        self.last_result = None
        self.last_candidate_path: Path | None = None
        self.is_running = False
        self._run_started_at: datetime | None = None
        self._current_run_fits_path: str | None = None

        self._setup_style()
        self._build_widgets()
        self._refresh_calibration_banner()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.minsize(720, 640)
        self.root.after(100, self._poll_queue)

    # --- UI構築 ---

    def _setup_style(self):
        style = ttk.Style(self.root)
        # Windowsのネイティブ感に近い"vista"テーマがあれば使う（なければ既定のまま）。
        if sys.platform == "win32" and "vista" in style.theme_names():
            style.theme_use("vista")

        style.configure("Instrument.TLabel", foreground="#555555", font=("", 9))
        style.configure("Banner.TLabel", foreground="#005a9e", font=("", 9, "bold"))
        style.configure("BannerMissing.TLabel", foreground="#8a8a8a", font=("", 9))
        style.configure("ConditionOk.TLabel", foreground="#1a7a1a", font=("", 9))
        style.configure("ConditionWarn.TLabel", foreground="#b05a00", font=("", 9))
        style.configure("SectionHeader.TLabelframe.Label", font=("", 9, "bold"))
        style.configure("StatusIdle.TLabel", foreground="#555555")
        style.configure("StatusRunning.TLabel", foreground="#005a9e", font=("", 9, "bold"))
        style.configure("StatusDone.TLabel", foreground="#1a7a1a", font=("", 9, "bold"))
        style.configure("StatusError.TLabel", foreground="#a01818", font=("", 9, "bold"))
        style.configure("Run.TButton", font=("", 10, "bold"))

    def _build_widgets(self):
        outer_pad = {"padx": 10, "pady": 6}
        field_pad = {"padx": 6, "pady": 4}

        container = ttk.Frame(self.root)
        container.grid(row=0, column=0, sticky="nsew", **outer_pad)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        header_frame = ttk.Frame(container)
        header_frame.grid(row=0, column=0, sticky="we", pady=(0, 6))
        header_frame.columnconfigure(0, weight=1)
        ttk.Label(header_frame, text=self.INSTRUMENT_LABEL, style="Instrument.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Button(header_frame, text="使い方ヘルプ", command=self._show_help).grid(row=0, column=1, sticky="e")

        self.calib_banner_var = tk.StringVar()
        self.calib_banner_label = ttk.Label(
            container, textvariable=self.calib_banner_var, style="Banner.TLabel", wraplength=680, justify="left"
        )
        self.calib_banner_label.grid(row=1, column=0, sticky="w", pady=(0, 8))

        # --- 入力セクション ---
        input_frame = ttk.LabelFrame(container, text="入力", style="SectionHeader.TLabelframe")
        input_frame.grid(row=2, column=0, sticky="we", pady=(0, 8))
        input_frame.columnconfigure(1, weight=1)

        ttk.Label(input_frame, text="解析対象FITSファイル (solved):").grid(row=0, column=0, sticky="w", **field_pad)
        self.fits_path_var = tk.StringVar(value=self.settings.get("last_fits_path", ""))
        ttk.Entry(input_frame, textvariable=self.fits_path_var).grid(row=0, column=1, sticky="we", **field_pad)
        ttk.Button(input_frame, text="参照...", command=self._browse_fits).grid(row=0, column=2, **field_pad)

        ttk.Label(input_frame, text="生データフォルダ (任意、hot pixel検出等に使用):").grid(
            row=1, column=0, sticky="w", **field_pad
        )
        self.raw_dir_var = tk.StringVar(value=self.settings.get("last_raw_dir", ""))
        ttk.Entry(input_frame, textvariable=self.raw_dir_var).grid(row=1, column=1, sticky="we", **field_pad)
        ttk.Button(input_frame, text="参照...", command=self._browse_raw_dir).grid(row=1, column=2, **field_pad)

        # --- 較正セクション ---
        calib_frame = ttk.LabelFrame(container, text="較正", style="SectionHeader.TLabelframe")
        calib_frame.grid(row=3, column=0, sticky="we", pady=(0, 8))
        calib_frame.columnconfigure(1, weight=1)

        ttk.Label(calib_frame, text="較正ストア (calibration_store.json):").grid(row=0, column=0, sticky="w", **field_pad)
        self.store_path_var = tk.StringVar(
            value=self.settings.get("calibration_store_path", str(APP_DIR / "calibration_store.json"))
        )
        ttk.Entry(calib_frame, textvariable=self.store_path_var).grid(row=0, column=1, sticky="we", **field_pad)
        ttk.Button(calib_frame, text="参照...", command=self._browse_store).grid(row=0, column=2, **field_pad)

        self.condition_check_var = tk.StringVar(value="")
        self.condition_check_label = ttk.Label(
            calib_frame, textvariable=self.condition_check_var, style="ConditionWarn.TLabel",
            wraplength=650, justify="left",
        )
        self.condition_check_label.grid(row=1, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 4))

        self.force_recal_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            calib_frame,
            text="強制再較正モード（--force-recalibrate相当。既知条件でもフル較正をやり直す。"
                 "較正ストアへは自動反映されません）",
            variable=self.force_recal_var,
        ).grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 4))

        # --- 実行セクション ---
        run_frame = ttk.Frame(container)
        run_frame.grid(row=4, column=0, sticky="we", pady=(0, 8))
        run_frame.columnconfigure(1, weight=1)

        self.run_button = ttk.Button(run_frame, text="解析実行", command=self._on_run_clicked, style="Run.TButton")
        self.run_button.grid(row=0, column=0, padx=(0, 8))
        self.progress = ttk.Progressbar(run_frame, mode="indeterminate", length=300)
        self.progress.grid(row=0, column=1, sticky="we", padx=(0, 8))
        self.status_var = tk.StringVar(value="待機中")
        self.status_label = ttk.Label(run_frame, textvariable=self.status_var, style="StatusIdle.TLabel", width=10)
        self.status_label.grid(row=0, column=2, sticky="w")

        # --- ログ ---
        ttk.Label(container, text="実行ログ:").grid(row=5, column=0, sticky="w", pady=(4, 2))
        self.log_text = scrolledtext.ScrolledText(
            container, width=90, height=16, state="normal", font=("Consolas", 9), wrap="word"
        )
        self.log_text.grid(row=6, column=0, sticky="nsew", pady=(0, 8))

        # --- 結果 ---
        result_frame = ttk.LabelFrame(container, text="結果", style="SectionHeader.TLabelframe")
        result_frame.grid(row=7, column=0, sticky="we", pady=(0, 8))
        self.result_var = tk.StringVar(value="（未実行）")
        ttk.Label(result_frame, textvariable=self.result_var, justify="left", wraplength=680).pack(
            anchor="w", padx=8, pady=6
        )

        # --- 出力操作 ---
        btn_frame = ttk.Frame(container)
        btn_frame.grid(row=8, column=0, sticky="w")
        self.open_output_button = ttk.Button(
            btn_frame, text="出力フォルダを開く", command=self._open_output_folder, state="disabled"
        )
        self.open_output_button.pack(side="left", padx=(0, 6))
        self.open_candidate_button = ttk.Button(
            btn_frame, text="較正候補ファイルを開く", command=self._open_candidate_file, state="disabled"
        )
        self.open_candidate_button.pack(side="left", padx=(0, 6))
        # 診断レポートは「何かおかしいと感じたときに、実行の成否に関わらずいつでも
        # 保存して開発担当者に送れる」ことを重視し、常時有効にしておく
        # （実行前・実行中に押しても、その時点の状態がそのままレポートされる）。
        self.save_report_button = ttk.Button(
            btn_frame, text="診断レポートを保存", command=self._save_diagnostic_report
        )
        self.save_report_button.pack(side="left")

        container.columnconfigure(0, weight=1)
        container.rowconfigure(6, weight=1)

    # --- 補助処理 ---

    def _refresh_calibration_banner(self):
        store_path = Path(self.store_path_var.get()) if self.store_path_var.get() else None
        if store_path is None or not store_path.exists():
            self.calib_banner_var.set("較正済み条件: 較正ストアファイルが見つかりません（パスを確認してください）")
            self.calib_banner_label.configure(style="BannerMissing.TLabel")
            return
        self.calib_banner_var.set(format_conditions_summary(store_path))
        self.calib_banner_label.configure(style="Banner.TLabel")

    def _check_condition_preview(self, *_args):
        fits_path = self.fits_path_var.get().strip()
        store_path_str = self.store_path_var.get().strip()
        if not fits_path or not Path(fits_path).exists():
            self.condition_check_var.set("")
            return
        try:
            from calibration_store import ObservationConditions, find_matching_entry

            header = astropy_fits.getheader(fits_path)
            conditions = ObservationConditions.from_header(header)
            store = load_store(Path(store_path_str)) if store_path_str else load_store()
            entry = find_matching_entry(conditions, store)
            cond_desc = (
                f"GAIN={conditions.gain}, ADCBITS={conditions.adcbits}, "
                f"STACKCNT={conditions.stackcnt}, EXPTIME={conditions.exptime_s}s"
            )
            if entry is not None:
                self.condition_check_var.set(f"✓ 観測条件（{cond_desc}）は較正済みです。高速パスで実行されます。")
                self.condition_check_label.configure(style="ConditionOk.TLabel")
            else:
                self.condition_check_var.set(
                    f"⚠ 観測条件（{cond_desc}）は較正ストアに未登録です。"
                    "フル較正パス（時間がかかります）で実行され、結果は要人間レビューの較正候補として保存されます。"
                )
                self.condition_check_label.configure(style="ConditionWarn.TLabel")
        except Exception as exc:
            self.condition_check_var.set(f"（観測条件の事前判定に失敗: {exc}）")
            self.condition_check_label.configure(style="ConditionWarn.TLabel")

    def _browse_store(self):
        path = filedialog.askopenfilename(
            title="calibration_store.jsonを選択",
            filetypes=[("JSON", "*.json"), ("すべてのファイル", "*.*")],
            initialdir=str(Path(self.store_path_var.get()).parent) if self.store_path_var.get() else str(APP_DIR),
        )
        if path:
            self.store_path_var.set(path)
            self._refresh_calibration_banner()
            self._check_condition_preview()

    def _browse_fits(self):
        path = filedialog.askopenfilename(
            title="解析対象のsolved FITSファイルを選択",
            filetypes=[("FITS", "*.fits *.fit *.fts"), ("すべてのファイル", "*.*")],
            initialdir=self.settings.get("last_fits_dir", str(APP_DIR)),
        )
        if path:
            self.fits_path_var.set(path)
            self.settings["last_fits_dir"] = str(Path(path).parent)
            self._check_condition_preview()

    def _browse_raw_dir(self):
        path = filedialog.askdirectory(
            title="生データフォルダ（lights/darks/flats/biasesを含む）を選択",
            initialdir=self.settings.get("last_raw_dir", str(APP_DIR)),
        )
        if path:
            self.raw_dir_var.set(path)

    def _on_run_clicked(self):
        if self.is_running:
            return
        fits_path_str = self.fits_path_var.get().strip()
        if not fits_path_str or not Path(fits_path_str).exists():
            messagebox.showerror("エラー", "解析対象のFITSファイルを指定してください。")
            return

        if self.force_recal_var.get():
            proceed = messagebox.askyesno(
                "確認",
                "強制再較正モードで実行します。既知の観測条件でもaperture半径・実効ゲイン・"
                "画像端補正をこのデータから再導出します（時間がかかります）。\n\n"
                "結果は較正ストアに自動反映されません（別途レビューが必要です）。続行しますか？",
            )
            if not proceed:
                return

        self.is_running = True
        self.run_button.configure(state="disabled")
        self.open_output_button.configure(state="disabled")
        self.open_candidate_button.configure(state="disabled")
        self.status_var.set("実行中...")
        self.status_label.configure(style="StatusRunning.TLabel")
        self.result_var.set("（実行中）")
        self.log_text.delete("1.0", "end")
        self.progress.start(12)

        # 実行ログの自動保存（logs/フォルダ）用に、この回の開始時刻と対象ファイルを覚えておく。
        self._run_started_at = datetime.now()
        self._current_run_fits_path = fits_path_str

        raw_dir_str = self.raw_dir_var.get().strip()
        store_path_str = self.store_path_var.get().strip()

        self.settings["last_fits_path"] = fits_path_str
        self.settings["last_raw_dir"] = raw_dir_str
        self.settings["calibration_store_path"] = store_path_str
        save_settings(self.settings)

        out_dir = APP_DIR / "outputs" / Path(fits_path_str).stem

        thread = threading.Thread(
            target=self._worker,
            args=(fits_path_str, raw_dir_str or None, store_path_str or None, self.force_recal_var.get(), out_dir),
            daemon=True,
        )
        thread.start()

    def _worker(self, fits_path_str, raw_dir_str, store_path_str, force_recal, out_dir):
        old_stdout = sys.stdout
        sys.stdout = QueueWriter(self.log_queue)
        try:
            result = run_pipeline(
                fits_path_str,
                raw_session_dir=raw_dir_str,
                store_path=store_path_str,
                force_recalibrate=force_recal,
                out_dir=out_dir,
            )
            self.log_queue.put({"type": "done", "result": result})
        except Exception as exc:
            self.log_queue.put({"type": "error", "exception": exc, "traceback": traceback.format_exc()})
        finally:
            sys.stdout = old_stdout

    def _poll_queue(self):
        try:
            while True:
                item = self.log_queue.get_nowait()
                if item["type"] == "log":
                    self.log_text.insert("end", item["text"])
                    self.log_text.see("end")
                elif item["type"] == "done":
                    self._on_finished(item["result"])
                elif item["type"] == "error":
                    self._on_error(item["exception"], item["traceback"])
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _on_finished(self, result):
        self.is_running = False
        self.progress.stop()
        self.run_button.configure(state="normal")
        self.status_var.set("完了")
        self.status_label.configure(style="StatusDone.TLabel")
        self.last_result = result

        s = result.summary
        cond_label = "既知条件（高速パス）" if result.known_condition else "未検証条件（フル較正パス・要人間レビュー）"
        warn_counts = {}
        for w in result.warnings:
            warn_counts[w.level] = warn_counts.get(w.level, 0) + 1
        warn_str = "、".join(f"{k}: {v}件" for k, v in warn_counts.items()) or "なし"

        text = (
            f"条件判定: {cond_label}\n"
            f"限界等級（基準色BP-RP={s.get('color_ref', float('nan')):.3f}）: "
            f"S/N=5 -> G={s.get('limiting_mag_sn5', float('nan')):.3f}, "
            f"S/N=3 -> G={s.get('limiting_mag_sn3', float('nan')):.3f}\n"
            f"色項 a = {s.get('color_term_a', float('nan')):.4f} ± {s.get('color_term_a_err', float('nan')):.4f}\n"
            f"m_zp = {s.get('m_zp', float('nan')):.4f} ± {s.get('m_zp_err', float('nan')):.4f}, "
            f"reduced χ² = {s.get('reduced_chi2', float('nan')):.3f}\n"
            f"フィット使用星数: {s.get('n_fit_used', '-')}/{s.get('n_fit_total', '-')}\n"
            f"警告: {warn_str}\n"
            f"出力先: {result.out_dir}"
        )
        self.result_var.set(text)
        self.open_output_button.configure(state="normal")

        candidate_path = result.out_dir / "calibration_candidate.json"
        if not result.known_condition and candidate_path.exists():
            self.last_candidate_path = candidate_path
            self.open_candidate_button.configure(state="normal")
        else:
            self.last_candidate_path = None
            self.open_candidate_button.configure(state="disabled")

        self._save_run_log(success=True)

        if any(w.level == "safety" for w in result.warnings):
            messagebox.showwarning(
                "安全装置の警告あり",
                "この結果には安全装置レベルの警告が含まれます。ログと結果を必ず確認してください。"
                "較正ストアへの反映（昇格）は、このGUIからは行えません。開発者によるレビュー付きの"
                "コマンドライン操作（--promote-calibration）で行ってください。",
            )

    def _on_error(self, exc: Exception, tb_text: str):
        self.is_running = False
        self.progress.stop()
        self.run_button.configure(state="normal")
        self.status_var.set("エラー")
        self.status_label.configure(style="StatusError.TLabel")

        user_message, title = _classify_error(exc)
        self.result_var.set(user_message)
        self.log_text.insert("end", "\n--- エラー（詳細はこちら） ---\n" + tb_text)
        self.log_text.see("end")
        self._save_run_log(success=False)
        messagebox.showerror(title, user_message)

    def _save_run_log(self, success: bool):
        """実行の成否に関わらず、毎回の実行ログをlogs/フォルダに自動保存する。
        あくまで裏方の記録なので、保存自体に失敗してもGUIの動作は止めない。"""
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            started_at = self._run_started_at or datetime.now()
            stem = Path(self._current_run_fits_path).stem if self._current_run_fits_path else "unknown"
            status = "OK" if success else "ERROR"
            log_path = LOGS_DIR / f"{started_at.strftime('%Y%m%d_%H%M%S')}_{stem}_{status}.log"
            log_path.write_text(self.log_text.get("1.0", "end"), encoding="utf-8")
        except OSError:
            pass

    def _show_help(self):
        win = tk.Toplevel(self.root)
        win.title("使い方ヘルプ")
        win.geometry("620x560")
        win.minsize(400, 300)
        text = scrolledtext.ScrolledText(win, wrap="word", font=("", 10))
        text.pack(fill="both", expand=True, padx=10, pady=10)
        text.insert("1.0", HELP_TEXT)
        text.configure(state="disabled")
        ttk.Button(win, text="閉じる", command=win.destroy).pack(pady=(0, 10))

    def _build_diagnostic_report(self) -> str:
        """他メンバーからの「おかしい」報告を診断するための1ファイル。
        画像データそのもの（大容量・機微情報になり得る）は含めず、ヘッダーのみを含める。"""
        lines: list[str] = []
        lines.append("=== 限界等級解析パイプライン 診断レポート ===")
        lines.append(f"生成日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        lines.append("--- アプリ情報 ---")
        lines.append(f"バージョン: {APP_VERSION}")
        lines.append(f"実行形態: {_get_runtime_info()}")
        lines.append(f"OS: {platform.platform()}")
        lines.append(f"Python: {platform.python_version()}")
        lines.append("")

        lines.append("--- 入力ファイル ---")
        fits_path_str = self.fits_path_var.get().strip()
        lines.append(f"FITSファイル: {fits_path_str or '(未選択)'}")
        if fits_path_str:
            if Path(fits_path_str).exists():
                try:
                    header = astropy_fits.getheader(fits_path_str)
                    lines.append("ヘッダー情報（画像データは含めません）:")
                    lines.append(header.tostring(sep="\n", padding=False))
                except Exception as exc:
                    lines.append(f"（ヘッダー取得失敗: {type(exc).__name__}: {exc}）")
            else:
                lines.append("（このファイルは現在見つかりません）")
        lines.append("")

        lines.append("--- 較正ストア ---")
        store_path_str = self.store_path_var.get().strip()
        lines.append(f"パス: {store_path_str or '(未設定)'}")
        if store_path_str and Path(store_path_str).exists():
            try:
                mtime = datetime.fromtimestamp(Path(store_path_str).stat().st_mtime)
                lines.append(f"最終更新日時（バージョンの目安）: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
                lines.append("内容:")
                lines.append(Path(store_path_str).read_text(encoding="utf-8"))
            except OSError as exc:
                lines.append(f"（読み込み失敗: {exc}）")
        else:
            lines.append("（このファイルは現在見つかりません）")
        lines.append("")

        lines.append("--- 実行ログ（画面に表示されている内容） ---")
        lines.append(self.log_text.get("1.0", "end"))

        # 公開の場所に貼られることがあるので、PCのユーザー名を含むパスは伏せる
        return _hide_home("\n".join(lines))

    def _save_diagnostic_report(self):
        default_name = f"diagnostic_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path = filedialog.asksaveasfilename(
            title="診断レポートを保存",
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("テキストファイル", "*.txt"), ("すべてのファイル", "*.*")],
        )
        if not path:
            return
        try:
            Path(path).write_text(self._build_diagnostic_report(), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("保存エラー", f"診断レポートの保存に失敗しました。\n\n{exc}")
            return
        messagebox.showinfo(
            "保存完了",
            f"診断レポートを保存しました：\n{path}\n\n"
            "このファイルを開発担当者に送ってください。",
        )

    def _open_output_folder(self):
        if self.last_result is not None and self.last_result.out_dir.exists():
            _open_path(self.last_result.out_dir)

    def _open_candidate_file(self):
        if self.last_candidate_path is not None and self.last_candidate_path.exists():
            _open_path(self.last_candidate_path)

    def _on_close(self):
        save_settings(self.settings)
        self.root.destroy()


def main():
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
