import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RANSACRegressor
from sklearn.metrics import r2_score
from scipy.optimize import curve_fit

def inverse_model(x, a, b):
    # y = a / (x + b) の逆数モデル
    return a / (x + b + 1e-6)

def main():
    # ユーザーが取得した10階調の実験データ [Intensity, Depth(mm)]
    data = np.array([
        [8.58, 75.0],
        [44.70, 30.0],  # ← 明らかな外れ値（ノイズ等によるAF誤作動）
        [64.84, 55.0],
        [84.42, 50.0],
        [118.44, 50.0],
        [134.48, 44.0],
        [168.32, 40.0],
        [190.01, 35.0],
        [216.98, 30.0],
        [234.42, 30.0]
    ])
    
    X = data[:, 0].reshape(-1, 1)
    y = data[:, 1]
    X_flat = data[:, 0]

    print("Fitting models with RANSAC (Outlier Rejection)...")

    # --- 1. 線形モデル (RANSAC) ---
    ransac_lin = RANSACRegressor(random_state=42, residual_threshold=5.0) # 誤差5mm以上を外れ値とみなす
    ransac_lin.fit(X, y)
    inlier_mask = ransac_lin.inlier_mask_
    outlier_mask = np.logical_not(inlier_mask)
    
    y_pred_lin = ransac_lin.predict(X)
    # inlierのみでR2スコアを計算
    r2_lin = r2_score(y[inlier_mask], y_pred_lin[inlier_mask])
    
    a_lin = ransac_lin.estimator_.coef_[0]
    b_lin = ransac_lin.estimator_.intercept_

    # --- 2. 逆数モデル (inlierデータのみ使ってCurve Fit) ---
    # RANSACが判定した「正常な点」だけを使って曲線をフィッティング
    X_inlier = X_flat[inlier_mask]
    y_inlier = y[inlier_mask]
    
    try:
        popt_inv, _ = curve_fit(inverse_model, X_inlier, y_inlier, p0=[2000, 10], maxfev=10000)
        y_pred_inv = inverse_model(X_inlier, *popt_inv)
        r2_inv = r2_score(y_inlier, y_pred_inv)
    except Exception as e:
        print("Inverse fitting failed:", e)
        r2_inv = -1

    # --- 結果の出力 ---
    print("-" * 30)
    print(f"Linear Model R2 (Inliers):  {r2_lin:.4f}")
    print(f"Inverse Model R2 (Inliers): {r2_inv:.4f}")
    print("-" * 30)

    # --- グラフ描画 ---
    plt.figure(figsize=(10, 6))
    
    # 生データのプロット（正常値と外れ値を色分け）
    plt.scatter(X_flat[inlier_mask], y[inlier_mask], color='black', s=60, label='Inliers (Valid points)')
    plt.scatter(X_flat[outlier_mask], y[outlier_mask], color='red', s=60, marker='x', label='Outliers (AF error)')
    
    # 近似曲線のプロット
    x_range = np.linspace(0, 255, 100).reshape(-1, 1)
    
    plt.plot(x_range, ransac_lin.predict(x_range), 'b--', 
             label=f'Linear Fit ($R^2$={r2_lin:.3f})')
    
    if r2_inv != -1:
        plt.plot(x_range, inverse_model(x_range.flatten(), *popt_inv), 'g-', linewidth=2,
                 label=f'Inverse Fit ($R^2$={r2_inv:.3f})')

    plt.title("Calibration Curve with Outlier Rejection (10 Levels)")
    plt.xlabel("AI Estimated Intensity (0-255)")
    plt.ylabel("Measured Focus Distance (mm)")
    plt.legend()
    plt.grid(True)
    
    plt.savefig("calibration_curve_10levels_ransac.png")
    plt.show()

if __name__ == "__main__":
    main()