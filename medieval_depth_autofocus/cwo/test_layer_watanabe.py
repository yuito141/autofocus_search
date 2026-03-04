import numpy as np
from skimage import io
from skimage.transform import resize

import cwo.utils as cwo
import cwo.diffract as diffract
from cwo.cgh_layer import *

def layer_test():
    # --- 1. 設定と準備 ---
    
    # 画像があるフォルダのパス (cwoフォルダ内)
    path = "cwo/" 

    # 画像の読み込み
    # rgb = cwo.load_img(path + "buddah_rgb.png")
    # dep = cwo.load_img(path + "buddah_dep.png")

    rgb = cwo.load_img(path + "medieval2_rgb.png")
    dep = cwo.load_img(path + "medieval2_dep.png")

    shape = (2048, 2048)
    rgb = resize(rgb, shape, anti_aliasing=True)
    dep = resize(dep, shape, anti_aliasing=True)

    # --- パラメータ設定 ---
    p = 8e-6          # ピクセルピッチ
    wl = 532e-9       # 波長
    z = 30e-3         # 基準距離
    thickness = 100e-3 # 厚み
    nz = 4            # レイヤー数
    
    dz = thickness / nz 

    # パラメータオブジェクトの作成
    params = diffract.Params()
    params.set_wavelength(wl)
    params.set_pitch((p, p))
    
    # ※ prop_gen = diffract.Diffract() は削除します (使いません)

    # --- 2. ホログラム生成 ---
    print("Generating Hologram...")
    
    # 【修正】クラスメソッドではなく、モジュール関数 diffract.angular2 を直接渡します
    # これによりエラー(AttributeError)を回避できます
    hol = layer(rgb, dep, z, thickness, nz, diffract.angular2, params)
    
    hol_file_name = f"medieval_{thickness}_{nz}.npy"
    np.save(hol_file_name, hol)
    print(f"Saved hologram to {hol_file_name}")

    # --- 3. 再生 (Reconstruction) ---
    print("Reconstructing...")
    
    # 生成したホログラムデータを使用
    u = hol
    
    for i in range(nz):
        # 距離計算
        rec_dist = -(z + (i) * dz)
        
        # 【修正】ここも diffract.angular を直接使います
        tmp = diffract.angular(u, rec_dist, params)

        # 強度取得
        tmp = np.abs(tmp)

        # 保存
        save_name = f"reconst_z{i}.jpg"
        cwo.save_img(save_name, tmp)
        print(f"Saved {save_name} (z={rec_dist:.4f}m)")

if __name__ == "__main__":
    layer_test()