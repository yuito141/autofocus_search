import numpy as np



def _flat_cos(lx, L, L0, k, a, b):
  t=0.0
  ret=0.0
  if (lx < (L - L0) / 2):
    t = a * (2.0 * lx / (L - L0) - 1.0)
    ret = np.cos(t)**k
  elif (lx > (L - L0) / 2 and lx <= (L + L0) / 2):
    ret = 1.0
  else:
    t = b * (2.0 * lx / (L + L0 + 2) - 1.0)
    ret = np.cos(t)**k
  
  return ret


def flat_cos(src, ratio, k):
  Ny, Nx = src.shape
  Lx = Nx
  L0x = Nx*ratio
  Ly = Ny
  L0y = Ny * ratio

  ax = -np.pi/2.0 * (Lx - L0x) / (L0x + 2 - Lx)
  bx = np.pi/2.0 * (Lx + L0x + 2) / (Lx - L0x - 2)
  ay = -np.pi/2.0 * (Ly - L0y) / (L0y + 2 - Ly)
  by = np.pi/2.0 * (Ly + L0y + 2) / (Ly - L0y - 2)

  for i in range(Ny):
    for j in range(Nx):
      lx = j + 1
      ly = i + 1
      cx = _flat_cos(lx, Lx, L0x, k, ax, bx)
      cy = _flat_cos(ly, Ly, L0y, k, ay, by)
      src[i,j] *= cx * cy
    
  return src