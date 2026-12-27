"""
Gaia DR3カタログの取得（設計仕様書 3章）

- astroquery.gaia.Gaia を用いて、画像WCSの中心RA/Decと視野半径から円形検索する。
- 主等級 phot_g_mean_mag に加え、色指数チェック用の phot_bp_mean_mag / phot_rp_mean_mag、
  品質管理用の ruwe を同時取得する。
- 等級上限は仕様書3章に明記された例示値 G<19（要調整）をそのまま初期値として使用する。

実装上の注意（動作検証で判明した問題への対処、設計判断ではない）：
- 本データ（RA~296度, Dec~45度、Cygnus方向の非常に密な視野）で、画像全体を1つの
  円形検索（半径0.63度）でクエリすると、Gaiaアーカイブのサーバー側処理が
  同期(sync)・非同期(async)いずれでもタイムアウトすることを実データで確認した
  （sync: 408 Job timeout/aborted、async: 600秒以上EXECUTINGのまま完了せず）。
  切り分けの結果、半径0.45度は約2秒で成功、0.48度以上は毎回タイムアウトしており、
  ネットワーク切断ではなくGaiaアーカイブ側のクエリプランの問題と判断した。
- 対策として、視野を安全半径（デフォルト0.4度、実測値に基づく）以下のタイルに
  分割し、タイルごとに同期クエリを行った上でsource_idで重複排除して結合する。
  これはクエリ手法の頑健性に関する実装上の対処であり、カタログ選定や等級上限と
  いった設計判断ではないため、仕様書12.4節の「純粋な実装上の問題」として
  Claude Code側で対応した。
- さらに、Gaiaアーカイブの同期(sync)エンドポイントは`Gaia.ROW_LIMIT`の設定に
  関わらず既定で2000行に結果を打ち切ること（エラーなし・警告なしで無言truncate
  される）を実データで確認した（今回の視野は非常に密なため、タイル分割後も
  1タイルあたり2000件を超える）。ADQLクエリに明示的な`TOP <N>`句を加えることで
  この打ち切りを回避できることを確認したため、`TOP`句で十分大きな上限を指定する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, unique, vstack
from astropy.wcs import WCS

# Gaiaアーカイブの同期クエリが安定して完了することを実データで確認できた
# 検索半径の上限（deg）。0.45度は成功、0.48度以上は毎回タイムアウトしたため、
# 安全マージンを取って0.4度とする。
SAFE_QUERY_RADIUS_DEG = 0.4

# 同期クエリの既定2000行打ち切りを回避するためのADQL TOP句の上限値。
# 実データ（1タイルあたり最大8390件を確認）に対して十分な余裕を持たせている。
QUERY_TOP_N = 100000


class GaiaQueryError(RuntimeError):
    """Gaiaアーカイブへの問い合わせに失敗したことを表す専用例外。
    ネットワーク未接続時や、Gaiaアーカイブ側の一時的な不調などが原因で発生する。
    GUI等の呼び出し側が、生のネットワーク例外ではなくこの分かりやすいメッセージを
    ユーザーに提示できるようにするために区別している。"""


@dataclass
class FieldGeometry:
    center: SkyCoord
    radius_deg: float


def compute_field_geometry(header: fits.Header) -> FieldGeometry:
    """WCSから画像中心のRA/Decと、画像四隅を包含する検索半径(deg)を求める。"""
    wcs = WCS(header)
    naxis1 = header["NAXIS1"]
    naxis2 = header["NAXIS2"]

    center_x = (naxis1 - 1) / 2.0
    center_y = (naxis2 - 1) / 2.0
    center_sky = wcs.pixel_to_world(center_x, center_y)

    corners_x = [0, naxis1 - 1, 0, naxis1 - 1]
    corners_y = [0, 0, naxis2 - 1, naxis2 - 1]
    corner_sky = wcs.pixel_to_world(corners_x, corners_y)
    separations = center_sky.separation(corner_sky)
    radius_deg = float(np.max(separations.deg))

    return FieldGeometry(center=center_sky, radius_deg=radius_deg)


def _compute_tiles(header: fits.Header, safe_radius_deg: float):
    """
    画像をNxNのピクセルグリッドに分割し、各タイルの中心RA/Decと
    タイルの4隅を包含する半径(deg)を返す。Nはタイル半径がsafe_radius_deg
    以下になるまで1から増やして探索する。
    """
    wcs = WCS(header)
    naxis1 = header["NAXIS1"]
    naxis2 = header["NAXIS2"]

    n = 1
    while True:
        tile_w = naxis1 / n
        tile_h = naxis2 / n
        max_radius = 0.0
        tiles = []
        for iy in range(n):
            for ix in range(n):
                x0, x1 = ix * tile_w, (ix + 1) * tile_w
                y0, y1 = iy * tile_h, (iy + 1) * tile_h
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                center_sky = wcs.pixel_to_world(cx, cy)
                corner_x = [x0, x1, x0, x1]
                corner_y = [y0, y0, y1, y1]
                corner_sky = wcs.pixel_to_world(corner_x, corner_y)
                radius = float(np.max(center_sky.separation(corner_sky).deg))
                max_radius = max(max_radius, radius)
                tiles.append((center_sky, radius))
        if max_radius <= safe_radius_deg or n >= 8:
            return tiles
        n += 1


def _is_overloaded(exc: Exception) -> bool:
    """Gaia側の混雑（HTTP 503）で断られたかどうか。"""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 503 or "Error 503" in str(exc)


def _run_query(gaia, query: str, use_async: bool):
    """1タイル分を問い合わせる。戻り値: (結果の表, 次からも非同期を使うか)

    同期の窓口は、Gaia側が混むと503で断られる（2026-12-27に確認）。同じときでも
    非同期（順番待ち）の窓口は通ったので、503のときは非同期に切り替える。
    """
    if not use_async:
        try:
            return gaia.launch_job(query).get_results(), False
        except OSError as exc:
            if not _is_overloaded(exc):
                raise
            print("  Gaiaが混雑しているため、順番待ちの方式に切り替えます（少し時間がかかります）。")
    return gaia.launch_job_async(query).get_results(), True


def fetch_gaia_catalog(header: fits.Header, mag_limit: float = 19.0):
    """
    画像WCSの視野をカバーする範囲でGaia DR3を検索する。

    視野全体を1回の円形検索で取得しようとするとGaiaアーカイブがタイムアウトする
    ことが実データで確認されたため（上記モジュールdocstring参照）、視野を安全な
    半径のタイルに分割してクエリし、結果を結合・重複排除する。

    戻り値: (astropy Table, FieldGeometry)
        Table列: source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag,
                  phot_rp_mean_mag, ruwe
        FieldGeometry: 画像全体の中心・半径（参考情報として返す）
    """
    from astroquery.gaia import Gaia

    Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
    Gaia.ROW_LIMIT = -1

    geometry = compute_field_geometry(header)
    tiles = _compute_tiles(header, SAFE_QUERY_RADIUS_DEG)

    tables = []
    use_async = False
    for center_sky, radius in tiles:
        ra = center_sky.ra.deg
        dec = center_sky.dec.deg
        query = f"""
        SELECT TOP {QUERY_TOP_N} source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag,
               phot_rp_mean_mag, ruwe
        FROM gaiadr3.gaia_source
        WHERE 1 = CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {ra}, {dec}, {radius})
        )
        AND phot_g_mean_mag < {mag_limit}
        """
        try:
            table, use_async = _run_query(Gaia, query, use_async)
            tables.append(table)
        except OSError as exc:
            # requests/urllib3・Pythonの生のsocket例外はいずれもOSErrorの
            # サブクラス（ConnectionError, TimeoutError, socket.gaierror等）であり、
            # ここで包括的に捕捉してよい。Gaiaクエリ呼び出し箇所だけに
            # スコープを絞っているため、無関係なOSErrorを誤って握りつぶす
            # 心配はない。
            raise GaiaQueryError(
                "Gaia DR3への問い合わせに失敗しました。インターネット接続を確認するか、"
                "しばらく待ってから再度実行してください。"
                f"（詳細: {type(exc).__name__}: {exc}）"
            ) from exc

    combined = vstack(tables)
    combined = unique(combined, keys="source_id")
    return combined, geometry
