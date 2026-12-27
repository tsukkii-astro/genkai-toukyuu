# フェーズD：GUIのexe化ビルドスクリプト（Windows / PyInstaller）。
#
# 使い方: プロジェクトルートで `.\build_exe.ps1` を実行する。
# 準備: requirements.txt のライブラリと PyInstaller（python -m pip install pyinstaller）を入れておく。
# 生成物: dist\genkai-toukyuu.exe （onefile、コンソール非表示）
# 名前を英数字にしているのは、日本語だとWindows PowerShell 5.1で文字化けするため。
#
# 注意（仕様書2.4節）：
# - calibration_store.json はこのexeに同梱しない。配布時は、共有フォルダ上の
#   calibration_store.json をGUIの「較正ストア」欄で明示的に指定する運用とする。
# - Gaia DR3への問い合わせにインターネット接続が必須。
# - 署名なしexeのため、初回実行時にWindows SmartScreen等の警告が出うる。
#
# --collect-all photutils / astroquery について（2026-09-26、実ビルドで検証済み）：
# これらのパッケージはPyInstallerの標準的な依存解析だけでは正しくパッケージ化
# できない（実際に空exeで検証し、下記2種のエラーで異常終了することを確認済み）。
# - photutils: importlib.metadataによる自パッケージのメタデータ参照
#   （PackageNotFoundError）と、Cython拡張(photutils.geometry.circular_overlap)
#   がC言語レベルで依存する photutils.geometry.core の欠落
#   （ModuleNotFoundError）の2つが原因。--collect-all で解消。
# - astroquery: __init__.py がインポート時にパッケージ同梱のCITATIONファイルを
#   読みに行くが、PyInstallerは非.pyデータファイルを自動収集しないため
#   FileNotFoundErrorになる。--collect-all で解消。
# 依存ライブラリを更新した場合は、必ず一度ビルド後のexeを
# （スクリプト実行ではなくexeとして）実際に動かして確認すること。

python -m PyInstaller `
    --noconfirm `
    --name genkai-toukyuu `
    --onefile `
    --noconsole `
    --paths src `
    --collect-all photutils `
    --collect-all astroquery `
    --exclude-module IPython --exclude-module ipykernel --exclude-module ipywidgets `
    --exclude-module jedi --exclude-module debugpy `
    --icon assets\app_icon.ico `
    --add-data "assets\app_icon.ico;." `
    src\gui.py

Write-Host ""
if ($LASTEXITCODE -ne 0) { Write-Host "ビルド失敗"; exit 1 }
Write-Host "ビルド完了: dist\genkai-toukyuu.exe"
Write-Host "配布時は、このexeと同じフォルダにcalibration_store.jsonへのショートカット、"
Write-Host "またはGUI初回起動時に共有フォルダ上のcalibration_store.jsonを「参照...」で指定してください。"
