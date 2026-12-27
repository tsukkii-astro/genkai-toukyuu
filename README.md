# 限界等級の測定プログラム

望遠鏡で撮った画像から、「どれくらい暗い星まで写っているか(限界等級)」を測るプログラムです。
AstroKIT の屋上望遠鏡(R200SS)とカメラ Apollo-M MAX の画像に合わせて作っています。ほかの機材では確かめていません。

- 星の位置と明るさは Gaia DR3 の星表を使います。インターネット接続が必要です。
- 主な結果は、S/N(信号とノイズの比)が5になる等級です。

## 1. 準備(最初の1回だけ)

### Windows でかんたんに使う(exe)

Python を入れなくても使えます。

1. このページの Releases から `genkai-toukyuu-(版)-windows.zip` をダウンロードして、**全部展開**する。
2. 展開したフォルダの `genkai-toukyuu.exe` を開く。画面が出るまで1分ほどかかることがあります。
3. [siril.org](https://siril.org/download/) から Siril を入れ、「2. 画像を用意する」に進む。

- **Windows の警告**: 「WindowsによってPCが保護されました」と出ることがあります。作者の署名がないためです。このページからダウンロードしたものか確かめ、心配なときは開かずに、下の Python を使う方法にしてください。
- **結果の場所**: exe と同じフォルダの `outputs` に保存します。書き込みできる場所(デスクトップやドキュメントなど)に置いてください。

### Python で使う

必要なもの:

| もの | 使いみち |
|---|---|
| Python 3.13 | このプログラムを動かす |
| Siril 1.4 以上 | 撮った画像を補正して1枚に重ねる |
| Astrometry.net のWebサイト | 画像に「空のどこか」の情報をつける |

#### Windows

1. [python.org](https://www.python.org/downloads/) から Python 3.13 を入れる。
2. [siril.org](https://siril.org/download/) から Siril を入れる。
3. このフォルダを PowerShell で開き、次を1行ずつ実行する。

```powershell
py -3.13 -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

#### Mac(未確認)

Mac ではまだ動作を確かめていません。うまくいかないときは教えてください。

1. [python.org](https://www.python.org/downloads/) から Python 3.13 を入れる(画面の表示に必要な部品も一緒に入ります)。
2. [siril.org](https://siril.org/download/) から Siril を入れる。
3. このフォルダをターミナルで開き、次を1行ずつ実行する。

```bash
python3.13 -m venv .venv
```
```bash
.venv/bin/python -m pip install -r requirements.txt
```

## 2. 画像を用意する

### 2-1. フォルダに分ける

撮った FITS ファイル(拡張子は `.fits`)を、1つのフォルダの中で4つに分けます。フォルダ名はこのとおりにしてください。

```
撮影した日の名前/
├── lights/   星の画像
├── darks/    ふたをして、星と同じ露出・Gainで撮った画像
├── flats/    一様に明るい面を撮った画像
└── biases/   ふたをして、最短の露出で撮った画像
```

カメラは **12bit** で撮ってください。8bit の画像は使えません。

### 2-2. Siril で1枚に重ねる

1. Siril を開き、作業フォルダを上の「撮影した日の名前」のフォルダにする。
2. スクリプトから `Mono_Preprocessing` を実行する(**カラー用は使わない**)。
3. できた `result_...fit` を確認する。

### 2-3. 位置の情報をつける

1. [nova.astrometry.net](https://nova.astrometry.net/) に、できた画像を送る。「公開しない」を選んでも一部は他の人から見えることがあるので、見られて困る画像は送らない。
2. 成功したら、結果のページから `new-image.fits` を保存する。

## 3. 測る

exe の人は `genkai-toukyuu.exe` を開きます。Python の人は、次のコマンドで画面が開きます。

Windows:

```powershell
.venv\Scripts\python src\gui.py
```

Mac:

```bash
.venv/bin/python src/gui.py
```

1. 「解析対象FITSファイル」に、2-3 で保存した `new-image.fits` を選ぶ。
2. 「生データフォルダ」に、2-1 のフォルダを選ぶ。
3. 「解析実行」を押して、数分待つ。

結果の読み方は [GUI利用ガイド.md](GUI利用ガイド.md) にあります。

画面を使わずに測ることもできます。

```powershell
.venv\Scripts\python src\pipeline.py "new-image.fits の場所" --raw-session-dir "2-1 のフォルダ"
```

## 4. うまくいかないとき

| 症状 | 見るところ |
|---|---|
| `ADCBITS` のエラー | 12bit で撮っていない |
| `NAXIS=3` のエラー | カラー用のスクリプトで重ねている |
| Gaia への問い合わせに失敗 | ネット接続。Gaia 側の混雑も多い(`503` と出る)。時間をおいてもう一度 |
| 「未検証条件」と出る | 保存済みの較正値がなく、画像ごとに測り直したという意味。今は必ず出る。異常ではない |
| 「safety」の警告 | 結果をそのまま使わず、連絡する |

質問や不具合は、GitHub の Issue か [note](https://note.com/tsukkii_astro_81) のコメントで受け付けます。どちらも誰でも読めるので、個人の情報は書かないでください。

## 5. 今わかっている問題

- 保存済みの較正値は、今は1件もない(`calibration_store.json` は空)。円の半径や画像の端の補正は、画像ごとに測り直す。
- `tools/preprocess_siril.py` は 2026-09-11 の観測専用。ほかの日の画像には、そのままでは使えない。
- 星の多い方向では、近くの星の光が混ざって限界等級が浅く出る。
- v0.1.0 の exe では、`stars.csv` の `sn`(星ごとの S/N)が画像の端の星ほど大きく出る(端では2〜3倍になることもある)。今のソースコードでは直してある。限界等級には影響しない。
- 直したあとの `sn` も、実際のばらつきから出した S/N より2〜4割ほど大きい(2026-09-11 の4回の撮影、14〜16等で確認)。目安として使う。
- 作者の PC 以外では、まだ動作を確かめていない。

## 6. フォルダの中身

| 場所 | 中身 |
|---|---|
| `src/` | プログラム本体 |
| `tools/` | 前処理や比較に使う道具 |
| `tests/` | 計算の確認 |
| `outputs/` | 測定の結果 |
| `限界等級解析パイプライン_設計仕様書.md` | 測り方のくわしい説明 |
| `実装進捗ログ.md` | 開発の記録 |

## 7. 使ってよい条件(ライセンス)

[PolyForm Noncommercial License 1.0.0](LICENSE.md) です。正式な条件は、英語の `LICENSE.md` です。

- **商用でなければ自由**: 個人の趣味や研究、学校や公的な研究機関などで、使う・直す・配ることができます。
- **配るとき**: `LICENSE.md` の文章と、先頭の `Required Notice` の行を一緒に渡してください。
- **商用で使いたいとき**: 先に許可が必要です。GitHub の Issue か note のコメントで連絡してください。
- **保証はありません**: 使って損害が出ても、作者は責任を負いません。
