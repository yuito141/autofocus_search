import cv2
import torch
import numpy as np
import os
import matplotlib.pyplot as plt

# 正しいライブラリとクラスをインポート
try:
    from depth_anything_3.api import DepthAnything3
except ImportError:
    import sys
    sys.path.append(os.getcwd())
    from depth_anything_3.api import DepthAnything3

def main():
    # --- 設定 ---
    # 1. 入力画像 (全焦点化したRGB画像) のパス
    image_path = "cwo/medieval2_rgb.png"
    # ※ .png か .jpg か確認してください。
    
    # 2. 出力先
    output_dir = "output_da3_metric_gt"
    os.makedirs(output_dir, exist_ok=True)
    
    # --- デバイス設定 ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- モデルの読み込み ---
    model_id = "depth-anything/DA3METRIC-LARGE"
    print(f"Loading Depth Anything V3 ({model_id})...")
    
    model = DepthAnything3.from_pretrained(model_id).to(device)
    model.eval()

    # --- 画像読み込み ---
    if not os.path.exists(image_path):
        print(f"Error: Input image not found at {image_path}")
        return

    # OpenCVで読み込み (BGR -> RGB)
    raw_image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
    
    # --- 推論 ---
    print("Running inference...")
    with torch.no_grad():
        # リスト形式で渡す
        prediction = model.inference([image_rgb])
        depth = prediction.depth

    # バッチ次元(N)を削除
    if depth.ndim == 3:
        depth = depth.squeeze(0)

    # --- 結果の保存 ---
    print("Saving results...")

    # 1. 生データ (.npy) - 解析・グラフ化用 (重要)
    npy_path = os.path.join(output_dir, "depth_metric_raw.npy")
    np.save(npy_path, depth)
    print(f"Saved raw depth data to {npy_path}")

    # --- 可視化用データの正規化 ---
    depth_min = depth.min()
    depth_max = depth.max()
    
    if depth_max - depth_min > 1e-6:
        depth_norm = (depth - depth_min) / (depth_max - depth_min)
    else:
        depth_norm = np.zeros_like(depth)

    # 2. カラーマップ画像 (確認用)
    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    depth_colormap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    cv2.imwrite(os.path.join(output_dir, "depth_metric_color.png"), depth_colormap)

    # 3. 白黒画像 (黒=手前, 白=奥)
    # Metric Depthは値が小さいほど手前なので、正規化そのままなら「黒が手前」になります
    cv2.imwrite(os.path.join(output_dir, "depth_metric_bw_black_near.png"), depth_uint8)

    # 4. 白黒画像 (白=手前, 黒=奥) ★おすすめ
    # 一般的なデプスマップのように「明るいほど手前」にしたい場合は反転させます
    depth_uint8_inv = ((1.0 - depth_norm) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "depth_metric_bw_white_near.png"), depth_uint8_inv)
    
    print("Saved visualization images (Color, BW, BW-Inverted)")

    # --- 簡易チェック ---
    print(f"\nDepth Stats (Metric):")
    print(f"  Min: {depth_min:.4f} m")
    print(f"  Max: {depth_max:.4f} m")

if __name__ == "__main__":
    main()