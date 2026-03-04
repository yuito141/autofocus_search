# Shimobaba 2025
# Zernike Polynomials

import math
import numpy as np



# def noll_to_nm(j):
#     if j <= 0:
#         raise ValueError("Noll index must be a positive integer (j>=1).")
#         n = 0
#     j1 = j - 1
#     while j1 > n:
#         n += 1
#         j1 -= n
#     m = (-n) + 2 * j1
#     return n, m

def noll_to_nm(j):
    if j <= 0:
        raise ValueError("Noll index must be a positive integer (j>=1).")
       
    n = int(np.sqrt(2 * j - 1) + 0.5) - 1
    if n % 2:
        m = 2 * int((2 * (j + 1) - n * (n + 1)) // 4) - 1
    else:
        m = 2 * int((2 * j + 1 - n * (n + 1)) // 4)
    return n, m * (-1)**(j % 2)


def radial_polynomial(n, m, r):
    m = abs(m)
    R = np.zeros_like(r)
    for s in range((n - m)//2 + 1):
        c = ((-1)**s * math.factorial(n - s)) / \
            (math.factorial(s) * math.factorial((n + m)//2 - s) * math.factorial((n - m)//2 - s))
        R += c * r**(n - 2*s)
    return R

def zernike_polynominal(n, m, r, theta):
    # n, m = noll_to_nm(j)
    R = radial_polynomial(n, m, r)
    if m == 0:
        Z = R
    elif m >= 0:
        Z = R * np.cos(m * theta) * math.sqrt(2)
    else:
        Z = R * np.sin(m * theta) * math.sqrt(2)
    return Z


def zernike_polynominal_analytical(n, m, r, theta, lib=np):
    # Zernike polynomials and their applications

    if lib==np:
        def tsqrt(val):
            return np.sqrt(float(val))
    else:
        def tsqrt(val):
            return lib.sqrt(lib.tensor(float(val), device=r.device, dtype=r.dtype))
    
    if n==0 and m==0:
        return lib.ones_like(r)
    elif n==1 and m==-1:
        return 2 * r * lib.sin(theta)
    elif n==1 and m==1:
        return 2 * r * lib.cos(theta)
    elif n==2 and m==-2:
        return tsqrt(6) * (r**2) * lib.sin(2 * theta)
    elif n==2 and m==0:
        return tsqrt(3) * (2 * (r**2) - 1)
    elif n==2 and m==2:
        return tsqrt(6) * (r**2) * lib.cos(2 * theta)
    elif n==3 and m==-3:
        return tsqrt(8) * (r**3) * lib.sin(3 * theta)
    elif n==3 and m==-1:
        return tsqrt(8) * (3 * (r**3) - 2 * r) * lib.sin(theta)
    elif n==3 and m==1:
        return tsqrt(8) * (3 * (r**3) - 2 * r) * lib.cos(theta)
    elif n==3 and m==3:
        return tsqrt(8) * (r**3) * lib.cos(3 * theta)
    elif n==4 and m==-4:
        return tsqrt(10) * (r**4) * lib.sin(4 * theta)
    elif n==4 and m==-2:
        return tsqrt(10) * (4 * (r**4) - 3 * (r**2)) * lib.sin(2 * theta)
    elif n==4 and m==0:
        return tsqrt(5) * (6 * (r**4) - 6 * (r**2)  + 1)
    elif n==4 and m==2:
        return tsqrt(10) * (4 * (r**4) - 3 * (r**2)) * lib.cos(2 * theta)
    elif n==4 and m==4:
        return tsqrt(10) * (r**4) * lib.cos(4 * theta)


if __name__ == "__main__":
    # # Example usage
    # for i in range(1, 20):
    #     print(i, noll_to_nm(i))

    N=2560
    Y, X = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)

    n,m=noll_to_nm(1000)
    print(n, m)
    # ana=zernike_polynominal_analytical(n,m, R, Theta)
    rec=zernike_polynominal(n,m, R, Theta)

    # print(ana, rec)
    # print(ana.shape, rec.shape)
    import utils
    # utils.save_img("z:/zernike4_ana.png", ana)
    utils.save_img("z:/zernike4.png", rec)

    
