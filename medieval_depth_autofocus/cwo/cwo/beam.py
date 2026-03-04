# Tomoyoshi Shimobaba 2024-

import math
import numpy as np
import scipy
from scipy import special



def hermite_gaussian_1d(n, z, wl, pit, nx, w0):
  wn = 2.0 * np.pi / wl
  two_pi = (2.0 / np.pi)**(1.0 / 4.0)
  sqrt2 = np.sqrt(2.0)
  zR = np.pi * w0 * w0 / wl
  psi_z = np.arctan(z / zR)
  R_z = z * (1.0 + zR / z * zR / z)
  z_zr = z / zR
  wz = w0 * np.sqrt(1.0 + (z_zr * z_zr))
  wz2 = wz * wz
  ph = ((2.0 * n + 1.0) * psi_z * 0.5)
  n_frac_wz = np.sqrt((2.0**n) * math.factorial(n) * wz)

  x = np.arange(-(nx//2), (nx+1)//2) * pit

  ph2 = wn * x * x / (2.0 * R_z)
  u = np.exp(-(ph + ph2)*1j)

  p_monic = special.hermite(n, monic=True)
  her_n =p_monic(sqrt2 * x / wz)
  u *= two_pi / n_frac_wz * her_n * np.exp(-x * x / wz2)
  return u

def hermite_gaussian(shape, pitch, wl, z, w0, mode_x, mode_y):
    
  px,py = pitch
  ny, nx= shape
  hn_x = hermite_gaussian_1d(mode_x, z, wl, px, nx, w0)
  hn_y = hermite_gaussian_1d(mode_y, z, wl, py, ny, w0)

  return np.outer(hn_y, hn_x)



def laguerre_gaussian(z, wl, pitch, shape, offset, w0, mode_p, mode_l):
  wn = 2 * np.pi / wl
  nx, ny = shape
  px, py = pitch
  ox, oy = offset
  abs_l = abs(mode_l)
  # sx, sy= beam_width

  sqrt_2 = np.sqrt(2.0)
  zR = np.pi * w0 * w0 / wl; # Rayleigh range
  wz = w0 * np.sqrt((z * z + zR * zR) / (zR * zR))

  c1 = np.sqrt((math.factorial(mode_p) * 2.0) / (np.pi * math.factorial(mode_p + abs_l))) / wz
  gouy_ph = -(2.0 * mode_p + abs_l + 1) * np.arctan(z / zR)
  gouy_c1 = 1j*gouy_ph
  gouy_c1 *= c1

  x = np.arange(-(nx//2), (nx+1)//2)
  y = np.arange(-(ny//2), (ny+1)//2)
  xx, yy = np.meshgrid(x*px, y*py)
  xx = xx - ox
  yy = yy + oy

  r = np.sqrt(xx * xx + yy * yy)
  phi = np.arctan2(yy, xx)
  c2 = pow(r * sqrt_2 / wz, abs_l) * np.exp(-r * r / (wz * wz))
  # c3 = std::assoc_laguerrel(mode_p, abs_l, (2.0 * r * r / (wz * wz)))
  c3 = scipy.special.assoc_laguerre((2.0 * r * r / (wz * wz)), mode_p, abs_l)
  c4 = np.exp(1j* mode_l * phi + wn * r * r * z / (2.0 * z * z + zR * zR))
  c4 *= gouy_c1
  c4 *= c2
  c4 *= c3

  return c4


def axicon(shape, order_axicon):
  nx, ny = shape
  nxh, nyh = nx//2, ny//2
  x = np.arange(0, nx)
  y = np.arange(0, ny)
  xx, yy = np.meshgrid(x, y)
  dx = (xx - nxh)
  dy = (yy - nyh)
  r = np.sqrt(dx*dx + dy*dy)
  radius=np.sqrt(nx/nx+ny*ny)  
  return np.exp(1j*(-2*np.pi * order_axicon* r / radius))


def axicon_vortex(pitch, shape, center, beam_width, order_axicon, order_vortex):
  # e.g.   x=axicon_vortex(pitch, shape, (shape[1]//2, shape[0]//2), shape, 50, 0)
  # nx, ny = shape
  # px, py = pitch
  # cx, cy = center
  # sx, sy = beam_width
  # sxh, syh  = sx //2, sy//2
  # x = np.arange(cx-sxh, cx+sxh)
  # y = np.arange(cy-syh, cy+syh)
  # xx, yy = np.meshgrid(x, y)
  # dx = (xx-cx)*px
  # dy = (yy-cy)*py
  # r = np.sqrt(dx*dx + dy*dy)
  # phi = np.arctan2(yy, xx)
  # return np.exp(1j*(-2*np.pi * order_axicon* r / (sx/2*px) + order_vortex * phi))

  nx, ny = shape
  px, py = pitch
  cx, cy = center
  sx, sy = beam_width
  nxh, nyh = nx//2, ny//2
  x = np.arange(0, sx)
  y = np.arange(0, sy)
  xx, yy = np.meshgrid(x, y)
  # xx = xx - cx
  # yy = yy - cy
  dx = (xx-nxh-cx)*px
  dy = (yy-nyh-cy)*py
  r = np.sqrt(dx*dx + dy*dy)
  phi = np.arctan2(dy, dx)
  return np.exp(1j*(-2*np.pi * order_axicon* r / (sx/2.0*px) + order_vortex * phi))
  # return np.exp(1j*(order_vortex * phi) )


def bessel(pitch, shape, kr, ell):
    """
    Generate a Bessel beam.
    Parameters:
    pitch: The pixel pitch (dx, dy) in meters.
    shape: The shape (height, width) of the output beam.
    kr: The radial wave number.
    ell: The azimuthal index.
    """
    ny, nx = shape[-2:]
    x= np.arange(-(nx//2), (nx+1)//2) / nx
    y= np.arange(-(ny//2), (ny+1)//2) / ny
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    Phi = np.arctan2(Y, X)
    U_amp = special.jv(ell, kr * R)
    U_phase = np.exp(1j * ell * Phi)
    return U_amp * U_phase




# def ince_gaussian(z, wl, pitch, shape, offset, w0, mode_p, mode_l):
#   wn = 2 * np.pi / wl
#   nx, ny = shape
#   px, py = pitch
#   ox, oy = offset
#   abs_l = abs(mode_l)
#   # sx, sy= beam_width

#   sqrt_2 = np.sqrt(2.0)
#   zR = np.pi * w0 * w0 / wl; # Rayleigh range
#   wz = w0 * np.sqrt((z * z + zR * zR) / (zR * zR))

#   c1 = np.sqrt((math.factorial(mode_p) * 2.0) / (np.pi * math.factorial(mode_p + abs_l))) / wz
#   gouy_ph = -(2.0 * mode_p + abs_l + 1) * np.arctan(z / zR)
#   gouy_c1 = 1j*gouy_ph
#   gouy_c1 *= c1

#   x = np.arange(-(nx//2), (nx+1)//2)
#   y = np.arange(-(ny//2), (ny+1)//2)
#   xx, yy = np.meshgrid(x*px, y*py)
#   xx = xx - ox
#   yy = yy + oy

#   r = np.sqrt(xx * xx + yy * yy)
#   phi = np.arctan2(yy, xx)
#   c2 = pow(r * sqrt_2 / wz, abs_l) * np.exp(-r * r / (wz * wz))
#   # c3 = std::assoc_laguerrel(mode_p, abs_l, (2.0 * r * r / (wz * wz)))
#   c3 = scipy.special.assoc_laguerre((2.0 * r * r / (wz * wz)), mode_p, abs_l)
#   c4 = np.exp(1j* mode_l * phi + wn * r * r * z / (2.0 * z * z + zR * zR))
#   c4 *= gouy_c1
#   c4 *= c2
#   c4 *= c3

#   return c4
