"""
GUIアプリ用アイコン（望遠鏡・星・月モチーフ）の生成スクリプト。

2026-09-28：以前はPillowのImageDrawで一から描画していたが、16px・24pxでの
見え方を実機で繰り返し確認した結果、ユーザー提供のデザイン（source_icon.png、
シンプルな白シルエット＋濃紺の完全不透明な単色背景）が最も小サイズでの視認性が
良かったため、これをベースに各サイズへリサイズする方式に切り替えた。
source_icon.pngは1024x1024・RGB（アルファなし）の正方形画像で、四隅まで単色の
濃紺で塗りつぶされている（透過やチェッカー柄の問題はない）。

前回（描画ベース版）で16px・24px専用の簡略デザインを別途用意する対応をした
理由は、単一の絵を縮小すると望遠鏡の筒や三脚の細部が潰れて見えたため。今回の
source_icon.pngは、望遠鏡自体がシンプルな塊として描かれており、星の数も
絞られているため、生成後に16px版を目視確認したところ、サイズ別の作り分けを
せず単純にリサイズするだけで十分な視認性が得られた（月＋望遠鏡のシルエットが
16pxでも判別できる）。そのため今回は簡略デザインの作り分けを廃止している。

再実行すれば同じ手順で app_icon.ico / app_icon.png を再生成できる
（デザインを差し替えたい場合は source_icon.png を置き換えて再実行する）。
"""

from pathlib import Path

from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
SOURCE_PATH = OUT_DIR / "source_icon.png"

# Windowsアイコンとして一般的に使われるサイズ一式。
ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]


def generate():
    source = Image.open(SOURCE_PATH).convert("RGB")

    png_path = OUT_DIR / "app_icon.png"
    ico_path = OUT_DIR / "app_icon.ico"
    source.resize((256, 256), Image.LANCZOS).save(png_path)

    # PillowのICO保存は、要求したサイズに「完全一致するサイズの画像」が
    # provided_ims（[base] + append_images）の中に無いと、意図せず
    # append_imagesの末尾要素を使い回してしまう実装上の癖がある
    # （PIL/IcoImagePlugin.py の _save 内、size不一致時のfor-elseブロック）。
    # これを避けるため、全サイズ分の画像をあらかじめ個別にリサイズして
    # 明示的に用意し、要求サイズと完全一致する画像を必ず用意しておく。
    images_by_size = {s: source.resize((s, s), Image.LANCZOS) for s in ICO_SIZES}
    ordered_sizes = sorted(ICO_SIZES, reverse=True)
    base = images_by_size[ordered_sizes[0]]
    append_images = [images_by_size[s] for s in ordered_sizes[1:]]

    base.save(
        ico_path,
        format="ICO",
        sizes=[(s, s) for s in ordered_sizes],
        append_images=append_images,
    )
    print(f"生成しました: {png_path}")
    print(f"生成しました: {ico_path}")


if __name__ == "__main__":
    generate()
