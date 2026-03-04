import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RANSACRegressor
from sklearn.metrics import r2_score
from scipy.optimize import curve_fit

def inverse_model(x, a, b):
    # y = a / (x + b) の逆数モデル
    return a / (x + b + 1e-6)

def main():
    # 15階調の実験データ [Mean Intensity, Best Focus Distance(mm)]
    data = np.array([
        [7.26, 76.0],
        [22.78, 73.0],
        [46.13, 30.0],  # ← 明らかな外れ値（ノイズによるAF誤作動）
        [60.70, 57.0],
        [78.80, 53.0],
        [87.62, 50.0],
        [111.66, 50.0],
        [126.38, 46.0],
        [143.78, 46.0],
        [165.85, 40.0],
        [172.95, 40.0],
        [193.68, 36.0],
        [212.20, 33.0],
        [230.20, 30.0],
        [239.18, 30.0]
    ])
    
    X = data[:, 0].reshape(-1, 1)
    y = data[:, 1]
    X_flat = data[:, 0]

    print("Fitting models with RANSAC (Outlier Rejection)...")

    # --- 1. 線形モデル (RANSAC) ---
    # residual_threshold=5.0: 直線から5mm以上外れたらノイズとみなす
    ransac_lin = RANSACRegressor(random_state=42, residual_threshold=5.0)
    ransac_lin.fit(X, y)
    inlier_mask = ransac_lin.inlier_mask_
    outlier_mask = np.logical_not(inlier_mask)
    
    y_pred_lin = ransac_lin.predict(X)
    r2_lin = r2_score(y[inlier_mask], y_pred_lin[inlier_mask])

    # --- 2. 逆数モデル (inlierデータのみ使ってCurve Fit) ---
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
    plt.scatter(X_flat[outlier_mask], y[outlier_mask], color='red', s=80, marker='x', label='Outliers (AF error)')
    
    # 近似曲線のプロット
    x_range = np.linspace(0, 255, 100).reshape(-1, 1)
    
    plt.plot(x_range, ransac_lin.predict(x_range), 'b--', 
             label=f'Linear Fit ($R^2$={r2_lin:.3f})')
    
    if r2_inv != -1:
        plt.plot(x_range, inverse_model(x_range.flatten(), *popt_inv), 'g-', linewidth=2,
                 label=f'Inverse Fit ($R^2$={r2_inv:.3f})')

    plt.title("Calibration Curve with Outlier Rejection (15 Levels)")
    plt.xlabel("AI Estimated Intensity (0-255)")
    plt.ylabel("Measured Focus Distance (mm)")
    plt.legend()
    plt.grid(True)
    
    plt.savefig("calibration_curve_15levels_ransac.png")
    plt.show()

if __name__ == "__main__":
    main()