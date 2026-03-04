import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
import cv2
import os
from scipy.ndimage import gaussian_filter

# 自作ライブラリ
import cwo.utils as cwo
import cwo.diffract as diffract

# --- ノイズ対策済みのLayer関数をここで定義 ---
def layer_robust(rgb, dep, z, thickness, nz, propagator, params, extract_depth=False):
    # 画像用(hol)とマスク用(hol_m)のバッファを用意
    hol = np.zeros(rgb.shape, dtype=np.complex64)
    hol_m = np.zeros(rgb.shape, dtype=np.complex64)
    
    # 深度マップの正規化（0 ～ nz-1 の範囲に収める）
    if np.max(dep) > 0:
        dep = (dep / np.max(dep) * (nz - 0.001)).astype(np.int32)
    else:
        dep = np.zeros_like(dep, dtype=np.int32)
    
    dz = thickness / nz
    wl = params.get_wavelength()

    for i in range(nz):
        tz = z + i * dz
        
        # マスク生成
        depext = np.where(dep == i, 1.0, 0.0)
        # エッジを少しぼかす
        depext = gaussian_filter(depext, sigma=0.5)
        depext = depext.astype(np.complex64)

        pad_mag = cwo.pad_magnigfication_params(rgb.shape, tz, params)

        # --- 画像成分 ---
        extract_rgb = rgb * depext
        extract_rgb = cwo.pad(extract_rgb, pad_mag, np)
        extract_rgb = propagator(extract_rgb, tz, params)
        extract_rgb = cwo.extract(extract_rgb, pad_mag)
        
        # --- マスク成分 ---
        extract_m = depext
        extract_m = cwo.pad(extract_m, pad_mag, np)
        extract_m = propagator(extract_m, tz, params)
        extract_m = cwo.extract(extract_m, pad_mag)
        
        # --- 位相因子 ---
        phase_factor = np.exp(-1j * 2.0 * np.pi / wl * tz)
        extract_rgb *= phase_factor
        extract_m *= phase_factor

        hol += extract_rgb
        hol_m += extract_m

    # --- 正則化付き割り算 ---
    mag_sq = np.abs(hol_m)**2
    epsilon = np.max(mag_sq) * 1e-3
    hol = hol * np.conj(hol_m) / (mag_sq + epsilon)

    return hol

def calculate_focus_score_tc(image, mask):
    pixels = image[mask > 0]
    if len(pixels) == 0: return 0.0
    mean_intensity = np.mean(pixels)
    variance_intensity = np.var(pixels)
    return np.sqrt(variance_intensity / (mean_intensity + 1e-6))

def main():
    # --- 1. 設定 ---
    path = "cwo/"
    output_dir = "analysis_gt_inverted/"
    os.makedirs(output_dir, exist_ok=True)

    # 画像読み込み
    rgb = cwo.load_img(path + "medieval2_rgb.png")
    dep_gt = cwo.load_img(path + "medieval2_dep.png") # 黒(0)=手前, 白(255)=奥

    # リサイズ
    shape = (2048, 2048)
    rgb = resize(rgb, shape, anti_aliasing=True)
    dep_gt = resize(dep_gt, shape, anti_aliasing=True)

    # 物理パラメータ
    p = 8e-6
    wl = 532e-9
    z0 = 30e-3         # 最も手前の距離 (30mm)
    thickness = 50e-3  # 厚み
    nz = 4             # 階調数

    dz = thickness / nz
    params = diffract.Params()
    params.set_wavelength(wl)
    params.set_pitch((p, p))

    # --- 2. ホログラム生成 (正解データ使用) ---
    print("Generating Hologram using Ground Truth (Black=Near)...")
    # 生成には「正しい物理関係（黒=手前）」のままの dep_gt を使います
    hol = layer_robust(rgb, dep_gt, z0, thickness, nz, diffract.angular2, params)
    print("Hologram generated.")

    # --- 3. 解析用デプスマップの作成 (白=手前 に反転) ---
    print("Creating Inverted Depth Map (White=Near) for Analysis...")
    
    # 0-1に正規化
    dep_norm = dep_gt / np.max(dep_gt)
    
    # 反転: 1.0(白) = 手前, 0.0(黒) = 奥
    dep_inverted = 1.0 - dep_norm
    
    # 0-255スケール (グラフ表示用)
    dep_ana_uint8 = (dep_inverted * 255).astype(np.uint8)

    # nz段階に量子化してインデックス化 (0, 1, 2, 3)
    # 値が大きい(白=手前)ほうが大きなインデックスになるようにマッピング
    dep_indices = (dep_inverted * (nz - 0.001)).astype(int)

    # 量子化画像を保存 (実験結果として使用可能)
    vis_factor = 255 // (nz - 1)
    quantized_vis = (dep_indices * vis_factor).astype(np.uint8)
    quantized_filename = f"{output_dir}quantized_gt_inverted_white_near.png"
    cv2.imwrite(quantized_filename, quantized_vis)
    print(f"Saved inverted quantized depth map to: {quantized_filename}")

    # --- 4. 解析ループ ---
    reconst_dists = np.arange(30, 81, 1) * 1e-3
    results_val = []
    results_depth = []

    for i in range(nz):
        print(f"\n--- Analyzing Region {i} (Inverted Level) ---")
        
        # マスク作成
        mask = (dep_indices == i).astype(np.uint8)
        
        if np.sum(mask) == 0:
            mean_val = 0
        else:
            mean_val = np.mean(dep_ana_uint8[mask > 0])
        
        results_val.append(mean_val)
        print(f"Target Grayscale (White=Near): {mean_val:.2f}")

        if np.sum(mask) < 100:
            print("Skipping (Too few pixels)")
            results_depth.append(np.nan)
            continue

        best_tc = -1
        best_dist = -1
        best_img = None

        for d in reconst_dists:
            rec_field = diffract.angular(hol, -d, params)
            rec_img = np.abs(rec_field)
            score = calculate_focus_score_tc(rec_img, mask)
            
            if score > best_tc:
                best_tc = score
                best_dist = d
                vis = rec_img.copy()
                vis = vis / np.max(vis) * 255
                vis = np.where(mask > 0, vis, vis * 0.3)
                best_img = vis.astype(np.uint8)

        results_depth.append(best_dist)
        print(f"Best Focus Distance: {best_dist*1000:.1f} mm (TC Score: {best_tc:.4f})")
        
        cv2.imwrite(f"{output_dir}layer_{i}_val_{int(mean_val)}_best_z_{int(best_dist*1000)}mm.jpg", best_img)

    # --- 5. グラフ化 ---
    print("\nPlotting results...")
    plt.figure(figsize=(10, 6))

    valid_idx = [k for k, x in enumerate(results_depth) if not np.isnan(x)]
    v_vals = [results_val[k] for k in valid_idx]
    v_deps = [results_depth[k] * 1000 for k in valid_idx]
    
    plt.plot(v_vals, v_deps, 'o-', linewidth=2, markersize=8, label='GT Inverted (White=Near)')

    # 理論線のプロット
    # 手前(30mm)が白(255)、奥(80mm)が黒(0) になるような線
    # dep_inverted = 1 - dep_norm
    # dep_norm = 0 (黒) -> z0 (30mm) -> dep_inverted = 1 (白)
    # dep_norm = 1 (白) -> z0+thickness (80mm) -> dep_inverted = 0 (黒)
    
    ideal_x = [255, 0]
    ideal_y = [30, 80] # mm
    plt.plot(ideal_x, ideal_y, 'r--', alpha=0.5, label='Ideal Relation')

    plt.title("GT Depth (Inverted) Intensity vs. Focus Distance")
    plt.xlabel("Grayscale Value (255=Near, 0=Far)")
    plt.ylabel("Focus Distance (mm)")
    plt.grid(True)
    plt.legend()
    plt.gca().invert_xaxis() # 軸を反転させて 255(手前) -> 0(奥) の順に見せることも可能ですが、今回はそのまま
    
    graph_path = f"{output_dir}gt_inverted_vs_focus_graph.png"
    plt.savefig(graph_path)
    print(f"Graph saved to: {graph_path}")
    plt.show()

if __name__ == "__main__":
    main()