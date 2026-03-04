# Tomoyoshi Shimobaba 2024-

def simple_threshold(pix, threshold, max, min):
    if pix > threshold:
      return max
    else:
      return min

def error_diffusion(src, quantizer, threshold=None, max=1.0, min=0.0):
  ny, nx = src.shape
  for y in range(ny):
    for x in range(nx):
      old_pixel = src[y, x]
      new_pixel = quantizer(old_pixel, threshold, max, min)
      src[y,x]=new_pixel
      quant_error=old_pixel-new_pixel

      if x < nx-1:
        src[y,x+1]+=quant_error*7./16
      elif x>0 and y < ny-1:
        src[y+1,x-1]+=quant_error*3./16
      elif y<ny-1:
        src[y+1,x]+=quant_error*5./16
      elif x < ny-1 and y<nx-1:
        src[y+1,x+1]+=quant_error*1./16
  
  return src