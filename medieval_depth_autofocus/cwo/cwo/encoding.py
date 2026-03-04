# Tomoyoshi Shimobaba 2024-


import numpy as np
import cwo.dither as dither   
import cwo.utils as cwo

# def aux_double_phase(arg, acos, x, y):
#   ph=0.0
#   if (x + y) % 2:
#     ph=arg[y,x]+acos[y,x]
#   else:
#     ph=arg[y,x]+acos[y,x]
#   return ph
  
def double_phase(u, return_complex=False):
  ny, nx=u.shape
  amp = np.abs(u)
  amp /= np.max(amp)
  arg = np.angle(u)
  acos = np.arccos(amp / 2.0)
  dbl = np.zeros(u.shape, np.complex64)
  for i in range(ny):
    for j in range(nx):
      if (j + i) % 2 == 0:
        dbl[i,j]=arg[i,j]+acos[i,j]
      else:
        dbl[i,j]=arg[i,j]-acos[i,j]
  if return_complex==False:
    return dbl
  else:
    return np.exp(1j * dbl)

  # func_aux=np.vectorize(aux_double_phase)
  # dbl = np.exp(1j * func_aux(arg, acos, np.arange(nx), np.arange(ny)) )
  # return np.exp(1j * dbl)



def error_diffusion_phase(src):

  def quantizer(pix, threshold):
    return np.exp(1j * np.angle(pix))

  return dither.error_diffusion(src, quantizer, None)
  # ny, nx=src.shape
  # for y in range(ny):
  #   for x in range(nx):
  #     old_pixel = src[y, x]
  #     new_pixel = np.exp(1j * np.angle(old_pixel))
  #     src[y,x]=new_pixel
  #     quant_error=old_pixel-new_pixel
  #     if x < nx-1:
  #       src[y,x+1]+=quant_error*7./16
  #     elif x>0 and y < ny-1:
  #       src[y+1,x-1]+=quant_error*3./16
  #     elif y<ny-1:
  #       src[y+1,x]+=quant_error*5./16
  #     elif x < ny-1 and y<nx-1:
  #       src[y+1,x+1]+=quant_error*1./16
  
  return src


def binary_amplitude_encoding_phase(src, return_complex=False):
  ny, nx = src.shape

  amp=np.abs(src)
  amp /= np.max(amp)
  arg=np.angle(src)
  reverse=1
  
  def quantizer(pix, threshold, max, min):
    if pix > threshold:
      return 1
    else:
      return 0
    
  amp=dither.error_diffusion(amp, quantizer, np.mean(amp))
  bae=amp*arg
  
  for y in range(ny):
    for x in range(nx):
      if amp[y,x]==0:
        bae[y,x]=reverse * np.pi
        reverse=reverse ^ 1
  
  if return_complex==False:
    return bae
  else:
    return np.exp(1j * bae)


  # return np.exp(1j*bae)


