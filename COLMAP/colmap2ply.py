"""sfm5.pyが作ったCOLMAPの三次元点を、ASCII形式のPLYへ変換する。

配置: COLMAP/colmap_to_ply.py
実行: リポジトリのルートからCOLMAPへ移動し、python colmap_to_ply.py
依存: Pythonの標準ライブラリのみ。NumPyやCOLMAPのインストールは不要。

パスはこのスクリプトの置き場所を基準にする。
入力: ../3DGS/input/colmap/sparse/0/points3D.txt
出力: output/pointcloud/points3D.ply

COLMAPの一行:
    POINT3D_ID X Y Z R G B ERROR [IMAGE_ID POINT2D_IDX ...]
PLYの一行（end_headerの後）:
    X Y Z R G B

座標系・尺度・色は入力のまま保存する。座標はdouble、RGBは0〜255のuchar。
点の間引きやフィルタリングは行わない。再実行時は出力PLYだけを更新する。
CloudCompareでは、出力したpoints3D.plyをFile > Openから開く。

仕様:
    https://colmap.github.io/format.html#points3d-txt
    https://www.cloudcompare.org/doc/wiki/index.php?title=FILE_I/O
"""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR.parent / "3DGS" / "input" / "colmap" / "sparse" / "0" / "points3D.txt"
OUTPUT_DIR = BASE_DIR / "output" / "pointcloud"
OUTPUT_PATH = OUTPUT_DIR / "points3D.ply"


def read_colmap_points(path):
    """入力層: COLMAPテキストから、各点のXYZとRGBを読み込む。"""
    points = []
    used_ids = set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 8 or (len(fields) - 8) % 2 != 0:
                raise ValueError(f"{path.name}:{line_number}: COLMAPの点データの列数が不正です。")

            try:
                point_id = int(fields[0])
                position = (float(fields[1]), float(fields[2]), float(fields[3]))
                color = (int(fields[4]), int(fields[5]), int(fields[6]))
                error = float(fields[7])
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: 数値として読めない値があります。") from exc

            if point_id < 0 or point_id in used_ids:
                raise ValueError(f"{path.name}:{line_number}: 点IDが負、または重複しています。")
            for coordinate in position:
                if not math.isfinite(coordinate):
                    raise ValueError(f"{path.name}:{line_number}: 座標に非有限値があります。")
            for channel in color:
                if channel < 0 or channel > 255:
                    raise ValueError(f"{path.name}:{line_number}: RGBは0〜255で指定してください。")
            if not math.isfinite(error) or error < 0:
                raise ValueError(f"{path.name}:{line_number}: 再投影誤差が不正です。")

            used_ids.add(point_id)
            points.append((position, color))

    if not points:
        raise ValueError(f"三次元点がありません: {path}")
    return points


def write_ascii_ply(path, points):
    """出力層: 読み込んだ点と色を、ヘッダー付きのASCII PLYとして保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    # 書き終えてから入れ替え、途中で失敗しても以前のPLYを残す。
    with TemporaryDirectory(prefix="ply_", dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        with staging.open("w", encoding="ascii", newline="\n") as stream:
            stream.write("ply\n")
            stream.write("format ascii 1.0\n")
            stream.write("comment Converted from COLMAP points3D.txt\n")
            stream.write(f"element vertex {len(points)}\n")
            stream.write("property double x\n")
            stream.write("property double y\n")
            stream.write("property double z\n")
            stream.write("property uchar red\n")
            stream.write("property uchar green\n")
            stream.write("property uchar blue\n")
            stream.write("end_header\n")

            for number, (position, color) in enumerate(points, start=1):
                fields = []
                for coordinate in position:
                    # float64の精度を保って、通常のテキストで書く。
                    fields.append(format(coordinate, ".17g"))
                for channel in color:
                    fields.append(str(channel))
                stream.write(" ".join(fields) + "\n")
                if number % 10000 == 0 or number == len(points):
                    print(f"PLY書き出し: {number}/{len(points)}点 ({number / len(points):.1%})", flush=True)
        staging.replace(path)


def main():
    try:
        print(f"入力: {INPUT_PATH}", flush=True)
        # 1. 入力: 点のXYZとRGBを読み込む。
        points = read_colmap_points(INPUT_PATH)
        print(f"読み込み完了: {len(points)}点", flush=True)
        # 2. 出力: 計算済みの座標・色を、そのままASCII PLYへ保存する。
        write_ascii_ply(OUTPUT_PATH, points)
        print(f"出力: {OUTPUT_PATH}", flush=True)
        print("完了: CloudCompareでpoints3D.plyを開いてください。", flush=True)
    except FileNotFoundError:
        print(f"入力ファイルがありません: {INPUT_PATH}\n"
              "sfm5.pyの出力先と、points3D.txtがあることを確認してください。", file=sys.stderr)
        raise SystemExit(1)
    except (OSError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
