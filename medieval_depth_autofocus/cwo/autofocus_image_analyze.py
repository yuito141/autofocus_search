import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
import cv2
import os

# 自作ライブラリのインポート
import cwo.utils as cwo
import cwo.diffract as diffract
from cwo.cgh_layer import layer

def calculate_focus_score_tc(image, mask):
    """
    Tensor Contrast (TC) 指標を計算します。
    TC = sqrt( Variance / (Mean + epsilon) )
    """
    # マスク領域内の画素を抽出
    pixels = image[mask > 0]
    
    # 画素がない場合はスコア0
    if len(pixels) == 0:
        return 0.0

    mean_intensity = np.mean(pixels)
    variance_intensity = np.var(pixels)
    
    # TC計算
    tc = np.sqrt(variance_intensity / (mean_intensity + 1e-6))
    return tc

def main():
    # --- 1. 設定と準備 ---
    # 【修正】生成用と解析用でレイヤー数を分けます
    nz_gen = 25         # ホログラム生成は4階調 (正解データに基づく)
    nz_ana = 25         # 解析は5階調 (推定デプスの詳細を見るため)
    path = "cwo/"
    output_dir = f"autofocus_analysis_estimated_depth_{nz_ana}levels_{nz_gen}layer/"
    os.makedirs(output_dir, exist_ok=True)

    # --- 画像の読み込み ---
    print("Loading images...")
    
    # 1. ホログラム生成用の画像 (正解データ)
    # 【修正】pathを結合して読み込みます
    rgb = cwo.load_img("medieval2_rgb.png")
    dep_for_gen = cwo.load_img("medieval2_dep.png")
    
    # 2. 解析対象のデプスマップ (Depth Anything V3 Metric出力など)
    target_dep_name = r"C:\Users\yuina\Downloads\depth_code\medieval_depth_autofocus\output_da3_metric\depth_metric_bw_white_near.png"
    
    # 【修正】絶対パスの場合はそのまま読み込みます
    if os.path.exists(target_dep_name):
        dep_for_analysis = cwo.load_img(target_dep_name)
    else:
        print(f"Error: {target_dep_name} not found.")
        print("Please check the file path.")
        return

    # リサイズ (2048x2048)
    shape = (2048, 2048)
    rgb = resize(rgb, shape, anti_aliasing=True)
    dep_for_gen = resize(dep_for_gen, shape, anti_aliasing=True)
    dep_for_analysis = resize(dep_for_analysis, shape, anti_aliasing=True)

    # 解析用デプスを0-255スケールに変換（グラフの横軸用）
    dep_ana_uint8 = (dep_for_analysis / np.max(dep_for_analysis) * 255).astype(np.uint8)

    # --- 物理パラメータ設定 ---
    p = 8e-6           # ピクセルピッチ
    wl = 532e-9        # 波長
    z0 = 30e-3         # 基準距離 (手前)
    thickness = 50e-3  # 厚み
    


    params = diffract.Params()
    params.set_wavelength(wl)
    params.set_pitch((p, p))

    # --- 2. ホログラム生成 ---
    print(f"Generating Hologram (nz={nz_gen})...")
    
    # ホログラムは正解データ(dep_for_gen)と nz_gen(4) で作成
    # ※ medieval2_dep.png は「黒=手前」の仕様で作られているため、そのまま layer関数に通すと
    #   i=0(黒) -> z0 (30mm)
    #   i=3(白) -> z0 + thickness (80mm)
    #   として生成されます。
    hol = layer(rgb, dep_for_gen, z0, thickness, nz_gen, diffract.angular2, params)
    
    print("Hologram generated.")

    # --- 3. 解析用デプスマップの階調化 ---
    print(f"Quantizing target depth into {nz_ana} levels for analysis...")
    
    # 解析用デプスを nz_ana(5) 段階に量子化
    dep_indices = (dep_for_analysis / np.max(dep_for_analysis) * (nz_ana - 0.001)).astype(int)

    # 可視化用に保存
    vis_factor = 255 // (nz_ana - 1)
    quantized_vis = (dep_indices * vis_factor).astype(np.uint8)
    cv2.imwrite(f"{output_dir}quantized_analysis_depth_{nz_ana}levels.png", quantized_vis)

    # --- 4. 解析ループ ---
    reconst_dists = np.arange(30, 81, 1) * 1e-3
    
    results_val = []   # 輝度値
    results_depth = [] # 合焦距離

    for i in range(nz_ana):
        print(f"\n--- Analyzing Region {i} (Level 0-{nz_ana-1}) ---")
        
        # マスク作成
        mask = (dep_indices == i).astype(np.uint8)
        
        if np.sum(mask) == 0:
            mean_val = 0
        else:
            mean_val = np.mean(dep_ana_uint8[mask > 0])
            
        results_val.append(mean_val)
        print(f"Mean Intensity: {mean_val:.2f}")

        # 画素数が少なすぎる場合はスキップ (ノイズ対策で閾値を少し上げています)
        if np.sum(mask) < 1000:
            print("Skipping (Too few pixels)")
            results_depth.append(np.nan)
            continue

        best_tc = -1
        best_dist = -1
        best_img = None

        # 距離を変えながら再生
        for d in reconst_dists:
            rec_field = diffract.angular(hol, -d, params)
            rec_img = np.abs(rec_field)
            
            tc_score = calculate_focus_score_tc(rec_img, mask)
            
            if tc_score > best_tc:
                best_tc = tc_score
                best_dist = d
                
                vis = rec_img.copy()
                vis = vis / np.max(vis) * 255
                vis = np.where(mask > 0, vis, vis * 0.3)
                best_img = vis.astype(np.uint8)

        results_depth.append(best_dist)
        print(f"Best Focus Distance: {best_dist*1000:.1f} mm (TC Score: {best_tc:.4f})")
        
        if best_img is not None:
            cv2.imwrite(f"{output_dir}region_{i}_best_z_{int(best_dist*1000)}mm.jpg", best_img)

    # --- 5. グラフ化 ---
    print("\nPlotting results...")
    plt.figure(figsize=(10, 6))

    # 計測値 (青線)
    valid_idx = [k for k, x in enumerate(results_depth) if not np.isnan(x)]
    v_vals = [results_val[k] for k in valid_idx]
    v_deps = [results_depth[k] * 1000 for k in valid_idx]
    
    plt.plot(v_vals, v_deps, 'o-', linewidth=2, markersize=8, label='Measured Focus (TC)')

    # 理想線 (赤点線)
    # 入力画像は「White Near (白=手前)」なので、
    # 輝度 255 (最大) -> 30mm
    # 輝度 0 (最小)   -> 80mm
    # となる右肩下がりの線が理想です。
    ideal_x = [0, 255]
    ideal_y = [z0*1000 + thickness*1000, z0*1000] # [80mm, 30mm]
    plt.plot(ideal_x, ideal_y, 'r--', alpha=0.5, label='Ideal (White=Near)')

    plt.title(f"Intensity ({nz_ana} levels) vs. Focus Distance")
    plt.xlabel("Grayscale Value (255=Near)")
    plt.ylabel("Focus Distance (mm)")
    plt.grid(True)
    plt.legend()
    
    graph_path = f"{output_dir}result_graph_{nz_ana}levels.png"
    plt.savefig(graph_path)
    print(f"Graph saved to: {graph_path}")
    plt.show()

if __name__ == "__main__":
    main()