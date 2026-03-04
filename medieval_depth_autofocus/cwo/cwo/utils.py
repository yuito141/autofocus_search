# Tomoyoshi Shimobaba 2024-





import os
import numpy as np
import cv2
import time


class Timer:
    """ Timer class for measuring elapsed time """
    __scale=1.0
    def __init__(self, unit="s"):
        if unit=="ms":
            self.__scale=1000.0
        elif unit=="us":
            self.__scale=1000000.0
        elif unit=="ns":
            self.__scale=1000000000.0
            
    def tick(self):
        self.start = time.perf_counter()

    def tock(self):
        return (time.perf_counter() - self.start) * self.__scale


def read_code(code_filename):
    """ Read .cu from file """
    try:
        with open(code_filename, 'r') as f:
            code = f.read()
    except FileNotFoundError:
        print(f"Error: File {code_filename} not found.")
        return None

    return code


def mkdir(path):
    os.makedirs(path, exist_ok=True)
    


def load_img(fname, read_color=False):
    try:
        u = cv2.imread(fname)
    except FileNotFoundError:
        print(f"cwo load_img error: File {fname} not found.")       
        return None
    
    if read_color is False:
        u = cv2.cvtColor(u, cv2.COLOR_BGR2GRAY)
    else:
        u = cv2.cvtColor(u, cv2.COLOR_BGR2RGB)
    u=u.astype(np.float64)
    return u


def load_images_as_tensor(fname, resize_shape, read_color=False):
    """ Load images as tensor
    Args:
        fname: filename or list of filenames
        resize_shape: tuple of (height, width) to resize the image        
        read_color: if True, read as RGB, otherwise as grayscale
    Returns:
        a: tensor of images, shape (num_images, 1, height, width) for grayscale or (num_images, 3, height, width) for RGB
    """
    u = cv2.imread(fname[0])
    num=len(fname)
    if read_color is False:
        
        a=np.zeros((num, 1, resize_shape[0], resize_shape[1]), np.float64)
        for i in range(num):
            u = cv2.imread(fname[i])
            # print("xxx ", u.shape)
            u = cv2.cvtColor(u, cv2.COLOR_BGR2GRAY)
            u = cv2.resize(u,(resize_shape[1],resize_shape[0]),interpolation=cv2.INTER_LINEAR)
            # u=np.swapaxes(u, -1, -2)
            # print("u.shape", u.shape)
            a[i, 0, :, :] = u.astype(np.float32)
        return a
    else:
        a=np.zeros((num, 3, resize_shape[0], resize_shape[1]), np.float32)
        for i in range(num):
            u = cv2.imread(fname[i])
            u = cv2.cvtColor(u, cv2.COLOR_BGR2RGB)
            u = cv2.resize(u,resize_shape,interpolation=cv2.INTER_LINEAR)
            a[i, 0, :, :] = u[:, :, 0].astype(np.float32)
            a[i, 1, :, :] = u[:, :, 1].astype(np.float32)
            a[i, 2, :, :] = u[:, :, 2].astype(np.float32)
        
        return a
        # u = cv2.cvtColor(u, cv2.COLOR_BGR2RGB)
    # u=u.astype(np.float64)
    return u


def save_minmax_as_txt(fname, u):
    """ Save min and max values of an image to a text file
    Args:
        fname: filename to save
        u: image to save (monochrome or RGB array)
    Returns:
        None
    """
    max_val = np.max(u)
    min_val = np.min(u)
    with open(fname, 'w') as f:
        f.write(f"{max_val}\n")
        f.write(f"{min_val}\n")

def load_minmax_from_txt(fname):
    """ Load min and max values of an image from a text file
    Args:
        fname: filename to load
    Returns:
        min_val: minimum value
        max_val: maximum value
    """
    with open(fname, 'r') as f:
        lines = f.readlines()
        max_val = float(lines[0].strip())
        min_val = float(lines[1].strip())
    return min_val, max_val

def load_images_as_complex(fname_real, fname_imag, minmax_real, minmax_imag):
    """ Load images as complex numbers from two image files
    Args:
        fname_real: filename of the real part
        fname_imag: filename of the imaginary part
        minmax_real: tuple of (min, max) for normalization
        minmax_imag: tuple of (min, max) for normalization
    Returns:
        complex image: complex array with real and imaginary parts
    Example:
        cwo.save_minmax_as_txt("z:/minmax_real.txt", np.real(a))
        cwo.save_minmax_as_txt("z:/minmax_imag.txt", np.imag(a))
        cwo.save_img("z:/_real.png", np.real(a))
        cwo.save_img("z:/_imag.png", np.imag(a))
        minmax_real = cwo.load_minmax_from_txt("z:/minmax_real.txt")
        minmax_imag = cwo.load_minmax_from_txt("z:/minmax_imag.txt")
        a = cwo.load_images_as_complex("z:/_real.png", "z:/_imag.png", minmax_real, minmax_imag)
    """ 

    real = load_img(fname_real)
    imag = load_img(fname_imag)
    real_restored = (real / 255.0) * (minmax_real[1] - minmax_real[0]) + minmax_real[0]
    imag_restored = (imag / 255.0) * (minmax_imag[1] - minmax_imag[0]) + minmax_imag[0]
    return real_restored + 1j * imag_restored


def save_img(fname, u, quality=95):
    """ Save image to file 
    Args:
        fname: filename to save
        u: image to save (monochrome or RGB array or list of 3 channels)
        quality: JPEG quality (0-100), default is 95
    Returns:    
        None
    """
   
    if isinstance(u, list):
        u = cv2.merge((u[2],u[1],u[0]))

    u=(u-np.min(u))/(np.max(u)-np.min(u))*255
    cv2.imwrite(fname, u,  [cv2.IMWRITE_JPEG_QUALITY, quality])

def load_bin(fname, shape, dtype):
    fp = open(fname, "rb")
    z = np.fromfile(fp, dtype, shape[1]*shape[0])
    z=np.reshape(z, shape)
    fp.close()
    return z

def load_arg(fname):
    u=load_img(fname)
    u=np.exp(1j*u/255*2*np.pi)
    return u




def wavenum(wl:float)->float:
    """ Calculate wavenumber from wavelength """
    return 2.0 * np.pi / wl

def pad_magnigfication_params(shape, z, params):
    """ Mgnification for padding calculated from parameters """

    wl=params.get_wavelength()
    pitch=params.get_pitch()
    anglex=np.arcsin(wl / (2.0 * pitch[0]))
    angley=np.arcsin(wl / (2.0 * pitch[1]))
    wx=int(z*np.tan(anglex) * 2.0 / pitch[0]) + shape[1]
    wy=int(z*np.tan(angley) * 2.0 / pitch[1]) + shape[0]

    print("wx, wy", wx, wy)

    return (wx/shape[0], wy/shape[1])



def pad(u, magnification=(2,2), lib=np):

    magx, magy = magnification
    
    ext=lib.zeros((int(u.shape[0] * magy), int(u.shape[1] * magx)), np.complex64) #zero padding for avoiding wraparound noise
    posx=(ext.shape[1]- u.shape[1]) // 2
    posy=(ext.shape[0]- u.shape[0]) // 2
    ext[posy : posy + u.shape[0], posx:posx+u.shape[1]] = u
    return ext

def extract(u, magnification=(2,2)):
    uy, ux = u.shape
    
    magx=magnification[0]
    magy=magnification[1]
    
    sx = int((ux+0.5) / magx) 
    sy = int((uy+0.5) / magy)

    posx=(ux - sx) // 2
    posy=(uy - sy) // 2

    return u[posy : posy + sy, posx:posx+sx]



def filter_4f(u, filter_size):
    """
    
    """
    ny, nx = u.shape
    nyh, nxh=ny//2, nx//2
    wx,wy=filter_size
    u=np.fft.fftshift(u)
    u=np.fft.fft2(u)
    u=np.fft.fftshift(u)
    mask=np.zeros(u.shape)
    mask[nyh-wy:nyh+wy, nxh-wx:nxh+wx]=1.0
    u *= mask
    u =np.fft.fftshift(u)
    u =np.fft.ifft2(u)
    u =np.fft.fftshift(u)
    return u

def carrier_spectrum_to_center(u, pos, filter_size, lib=np, fname=None):
    '''
    Spectrum modulated by carrier moves to the center
    e.g. for off-axis holography, this function can be used for extracting target specrtum and moving to the center
    Args:
        u: off-axis spectrum
        pos: position of the center
        filter_size: size of the filter
    Returns:
        u: spectrum moved to the center
    '''
    ny, nx = u.shape
    nyh, nxh=ny//2, nx//2
    posx, posy=pos
    u=np.fft.fftshift(u)
    u=np.fft.fft2(u)
    u=np.fft.fftshift(u)
    if fname is not None:
        save_img(fname+"spectrum"+".jpg", np.log(np.abs(u)+1))
    wx,wy=filter_size
    xxx=u[posy-wy:posy+wy, posx-wx:posx+wx]
    u=np.zeros(u.shape,dtype=np.complex64)
    u[nyh-wy:nyh+wy, nxh-wx:nxh+wx]=xxx
    u=np.fft.fftshift(u)
    u=np.fft.ifft2(u)
    u=np.fft.fftshift(u)
    return u



def linear_phase(shape, wave_num, lib=np):
    xx=np.arange(shape[1])
    yy=np.arange(shape[0])
    x, y = lib.meshgrid(xx, yy)
    kx=wave_num[0]
    ky=wave_num[1]

    return lib.exp(1j * (kx * x + ky * y))


def quadratic_phase(shape, position_xy, focus_length, wl, pitch, lib=np):
    ny, nx=shape
    fx, fy=position_xy
    px, py=pitch
    xx = lib.arange(-(nx//2), (nx+1)//2)
    yy = lib.arange(-(ny//2), (ny+1)//2)
    x, y = lib.meshgrid(xx, yy, indexing="xy")
    # return lib.exp(1j * ((x*px-fx)**2 + (y*py-fy)**2))/(wl*focus_length[1])
    return lib.exp(1j *np.pi*((x*px-fx)**2/(wl*focus_length[0]) + (y*py-fy)**2/(wl*focus_length[1])))



def indane(u, gauss_c):
  #gauss_c : dismetert of gaussian (pixel unit). e.g., if u has 1024x1024 pixels, gauss_c=800. 

  a = (u**0.24+(1-u)*0.5+u**2)/2
  # z=0.1
  # a = (u**(0.75*z+0.25)+(1.0-u) * 0.4*(1.0-z)+u**(2.0-z))/2.0

  def gaussian(shape, gauss_c):
    g=np.zeros(shape)
    x = np.arange(0, shape[1])
    y = np.arange(0, shape[0])
    xx, yy = np.meshgrid(x-shape[1]//2, y-shape[0]//2)
    g=np.exp(-(xx*xx+yy*yy)/(gauss_c*gauss_c))
    g /= np.sum(g)
    return g
    
  g=gaussian(u.shape, gauss_c)
  
  id = np.fft.fft2(u)
  g = np.fft.fft2(g)
  id*=g
  id=np.fft.ifft2(id)
  id=np.abs(id)

  # cwo.save_img("z:/gauss.jpg",id)
  id /= u
  a = a**id
  return a

def threshold_hist(u, std_dev, lib=np):
    ave=lib.mean(u)
    std_v=lib.std(u)
    u = lib.where(u > ave+std_dev*std_v, ave+std_dev*std_v, u)
    u = lib.where(u < ave-std_dev*std_v, ave-std_dev*std_v, u)
    return u

