# Tomoyoshi Shimobaba 2025-

import numpy as np
import cwo.utils as cwo
from cwo.diffract import *
import cwo.fresnel_integral as fi

def average_subtractiopn(u, z, params, W=4):
  """
  周辺の平均値を引くことで、リングイングアーティファクトを低減する。
  u: 入力波面 （他のリンギングリダクションとは異なり，伝搬前の入力波面）
  z: 伝搬距離
  params: Paramsオブジェクト
  W: 周辺の幅
  return: 平均値を引いた波面
  参考文献:
  Shimobaba, Tomoyoshi, et al. Mitigating ringing artifacts in diffraction calculations using average subtractions. Applied Optics 60.22 (2021): 6393-6399.
  """
  ny, nx=u.shape[-2:]
  ave=np.average(u[0:W, :])
  ave+=np.average(u[ny-1-W:ny-1, :])
  ave+=np.average(u[:, 0:W])
  ave+=np.average(u[:, nx-1-W:nx-1])
  ave/=4.0
  
  u -= ave

  prop=Diffract()
  u=cwo.pad(u)
  u=prop.angular(u, z, params)

  blank_ave=np.zeros(u.shape, dtype=np.complex64)
  blank_ave.flat=ave

  blank_ave=cwo.pad(blank_ave)
  blank_ave=prop.angular(blank_ave, z, params)
  blank_ave=cwo.extract(blank_ave)

  u += blank_ave

  return cwo.extract(u)



def blank_aperture(u, z, params, correction_global_phase=True):
  """
  Nagahama, Yuki. Reducing ringing artifacts for hologram reconstruction by extracting patterns of ringing artifacts. Optics Continuum 2.2 (2023): 361-369.
  """
  if correction_global_phase is True:
    wn=2.0*np.pi/params.get_wavelength()
    global_phase=np.exp(1j*wn*z)
  else:
    global_phase=1.0

  prop=Diffract()
  blank = np.ones(u.shape, dtype=np.complex64)
  blank=cwo.pad(blank)
  blank=prop.angular(blank, z, params)
  blank=cwo.extract(blank)

  return u / blank * global_phase


def fresnel_integral(u, z, params, type="Li", correction_global_phase=True):
    """
    Shimobaba, Tomoyoshi, et al. Fast ringing artifact reduction in diffraction calculations using Fresnel integrals. Journal of Optics 27.5 (2025): 055705.
    """
    if correction_global_phase is True:
      wn=2.0*np.pi/params.get_wavelength()
      global_phase=np.exp(1j*wn*z)
    else:
      global_phase=1.0

    if type=="Li":
      func_c=fi.li_fresnel_c
      func_s=fi.li_fresnel_s
    elif type=="Mielenz":
      func_c=fi.mielenz_fresnel_c
      func_s=fi.mielenz_fresnel_s
    elif type=="Roy":
      func_c=fi.roy2_fresnel_c
      func_s=fi.roy2_fresnel_s
    else:
      print("Error: type should be Li, Mielenz, or Roy")
      return u

    wl=params.get_wavelength()
    pitch=params.get_pitch()
    fresnel=fi.fresnel_integral(func_c,func_s, u.shape, wl, z, pitch, (0,0), u.shape)
    
    return u / fresnel * global_phase
