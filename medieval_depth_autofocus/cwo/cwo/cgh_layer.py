# Tomoyoshi Shimobaba 2024-

import numpy as np
import cupy as cp
import cwo.utils as cwo
import cwo.diffract as diffract
from scipy.ndimage import gaussian_filter

def layer(rgb, dep, z, thickness, nz, propagator, params, extract_depth=False):

    # 画像用(hol)とマスク用(hol_m)のバッファを用意
    hol = np.zeros(rgb.shape, dtype=np.complex64)
    hol_m = np.zeros(rgb.shape, dtype=np.complex64)
    
    # 深度マップの正規化（0 ～ nz-1 の範囲に収める）
    # ※以前のコードでは最大値が nz になり、ループ範囲外で無視される画素があったのを修正
    if np.max(dep) > 0:
        dep = (dep / np.max(dep) * (nz - 0.001)).astype(np.int32)
    else:
        dep = np.zeros_like(dep, dtype=np.int32)
    
    dz = thickness / nz
    wl = params.get_wavelength()

    for i in range(nz):
        tz = z + i * dz
        
        # マスク生成: レイヤーが存在する場所を 1.0, それ以外を 0.0
        depext = np.where(dep == i, 1.0, 0.0)

        # 【ノイズ対策1】マスクのエッジをわずかにぼかす（回折リンギングの低減）
        # 鮮明さを優先したい場合は sigma=0 にしてください
        depext = gaussian_filter(depext, sigma=0.5)
        
        # 複素数型に変換
        depext = depext.astype(np.complex64)

        if extract_depth:
            cwo.save_img("z:/lay"+str(i)+".jpg", np.real(rgb) * np.real(depext))

        pad_mag = cwo.pad_magnigfication_params(rgb.shape, tz, params)

        # --- 1. 画像成分の伝搬 ---
        extract_rgb = rgb * depext
        extract_rgb = cwo.pad(extract_rgb, pad_mag, np)
        extract_rgb = propagator(extract_rgb, tz, params) # paramsを渡す
        extract_rgb = cwo.extract(extract_rgb, pad_mag)
        
        # --- 2. マスク成分の伝搬 ---
        extract_m = depext # マスクそのもの
        extract_m = cwo.pad(extract_m, pad_mag, np)
        extract_m = propagator(extract_m, tz, params) # paramsを渡す
        extract_m = cwo.extract(extract_m, pad_mag)
        
        # --- 3. 位相因子の適用 ---
        phase_factor = np.exp(-1j * 2.0 * np.pi / wl * tz)
        extract_rgb *= phase_factor
        extract_m *= phase_factor

        # --- 4. 累積 ---
        hol += extract_rgb
        hol_m += extract_m

    # 【ノイズ対策2】正則化付き割り算 (Regularized Division)
    # 単純な hol / hol_m だと、hol_mが0に近い場所でノイズが爆発します。
    # これを防ぐため、分母に小さな値(epsilon)を足して安定させます。
    
    # マスク強度の計算
    mag_sq = np.abs(hol_m)**2
    
    # 安定化係数 epsilon: 最大強度の 0.01% ～ 0.1% 程度が目安
    # ノイズがまだある場合は 1e-3, 1e-2 と大きくしてみてください
    epsilon = np.max(mag_sq) * 1e-3
    
    # 割り算の実行: a / b  ->  (a * conj(b)) / (|b|^2 + epsilon)
    hol = hol * np.conj(hol_m) / (mag_sq + epsilon)

    return hol

# ... (split_lohmann関数はそのまま) ...
def split_lohmann(img, depth, wl, pp, alpha, c0=0.02, f0=150e-3):
    # curvature of the cubic phase plate
    # wave length
    # focus point length
    # pixel pitch
    # depth range
    # curvature of the cubic phase plate

    # Assign random phase
    p0 = np.random.uniform(0, 2*np.pi, img.shape)
    u = np.sqrt(img) * np.exp(1j * p0)


    # # Zero padding
    ysize, xsize = img.shape
    size=xsize
    # # ex = np.ceil(np.log2((ysize, xsize))).max().astype('int')
    # # size = 2**(ex+1)
    # # ypad, xpad = (size-ysize)//2, (size-xsize)//2

    # # u = np.pad(u, ((ypad, ypad), (xpad, xpad)))

    
    # FFT 1
    u = np.fft.fftshift(u)
    u = np.fft.fft2(u)
    u = np.fft.fftshift(u)

    # Cubic phase plate 1
    sizeh = size//2
    x = np.linspace(-sizeh, sizeh-1, size)
    y = np.linspace(-sizeh, sizeh-1, size)
    X, Y = np.meshgrid(x, y)

    px0, py0=(wl*f0)/(size*pp), (wl*f0)/(size*pp)
    X0 = X*px0
    Y0 = Y*py0
    # X0 = X*p
    # Y0 = Y*p
    cub = np.exp(-1j * 2*np.pi * (X0**3 + Y0**3) / (wl * c0))
    u=u*cub

    # FFT 2
    u = np.fft.fftshift(u)
    u = np.fft.ifft2(u)
    u = np.fft.fftshift(u)

    # Virtual phase ramp by depth
    # depth = np.pad(depth, ((ypad, ypad), (xpad, xpad)))
    # mid = (depth.max() - depth.min()) / 2
    # z = alpha/2 * (depth - mid) / (depth.max() - mid)
    z = alpha * (depth - depth.min()) / (depth.max() - depth.min())
    v = - z * c0 / (6 * (f0**3))
    px1, py1=(wl*f0)/(size*px0), (wl*f0)/(size*py0)
    X1 = X*px1
    Y1 = Y*py1

    ramp = np.exp(-1j * 2 * np.pi * (X1 + Y1) * v / wl)
    u= ramp * u

    # FFT 3
    u = np.fft.fftshift(u)
    u = np.fft.fft2(u)
    u = np.fft.fftshift(u)

    # Cubic phase plate 2
    px2, py2=(wl*f0)/(size*px1), (wl*f0)/(size*py1)
    X2 = X*px2
    Y2 = Y*py2

    cub = np.exp(1j * 2*np.pi * (X2**3 + Y2**3) / (wl * c0))
    h = cub * u
    h = np.fft.fftshift(h)
    h = np.fft.ifft2( h)
    h = np.fft.fftshift(h)
    px3, py3=(wl*f0)/(size*px2), (wl*f0)/(size*py2)
    # print("final ", px3)
  
    return h