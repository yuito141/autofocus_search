# author: Tomoyoshi Shimobaba 
# 2024-

import numpy as np

_lib=np
def set_lib(lib):
    global _lib
    _lib=lib


##
def angular_transfer(shape, z, params):
    px, py=params.get_pitch()
    wl = params.get_wavelength()
    ny, nx = shape[-2:]
    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)
    xx, yy = _lib.meshgrid(x, y, indexing="xy")
    dx=1.0/(nx*px)
    dy=1.0/(ny*py)
    trans = _lib.exp(1j * 2.0 * np.pi * z * _lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2))
    return trans

## 
def prop_2fft_transfer(u, transfer):
    u=_lib.fft.fftshift(u)
    u=_lib.fft.fft2(u)
    u=_lib.fft.fftshift(u)
    u *= transfer
    u=_lib.fft.fftshift(u)
    u=_lib.fft.ifft2(u)
    u=_lib.fft.fftshift(u)
    return u


##
## Angular spectrum method
##

def __angular_band(shape, z, params):
    wl = params.get_wavelength()
    ny, nx = shape[-2:]

    pitch_src=params.get_src_pitch()
    offset_src=params.get_src_offset()
    offset_dst=params.get_dst_offset()

    ox=offset_dst[0]-offset_src[0]
    oy=offset_dst[1]-offset_src[1]
    sx=nx*pitch_src[0]
    sy=ny*pitch_src[1]
    fx=1.0/sx
    fy=1.0/sy

    def __freq_lim(offset,wl,f,z):
        a = 1.0 / (offset + 1.0 / (2.0 * f))
        b = z * z * a * a + 1.0
        return 1.0 / (wl * np.sqrt(b))
    
    fx_plus = int(__freq_lim(ox, wl, +fx, z) / fx)
    fx_minus = int(__freq_lim(ox, wl, -fx, z) / fx)
    fy_plus = int(__freq_lim(oy, wl, +fy, z) / fy)
    fy_minus = int(__freq_lim(oy, wl, -fy, z) / fy)

    fx_c=fy_c=0
    fx_w=fy_w=0

    if (ox > sx):
        fx_c = (fx_plus + fx_minus) / 2.0
        fx_w = fx_plus - fx_minus
    elif (ox >= -sx and ox < sx): 
        fx_c = (fx_plus - fx_minus) / 2.0
        fx_w = fx_plus + fx_minus
    else:
        fx_c = -(fx_plus + fx_minus) / 2.0
        fx_w = fx_minus - fx_plus

    if (oy > sy):
        fy_c = (fy_plus + fy_minus) / 2.0
        fy_w = fy_plus - fy_minus
    elif (oy >= -sy and oy < sy):
        fy_c = (fy_plus - fy_minus) / 2.0
        fy_w = fy_plus + fy_minus
    else:
        fy_c = -(fy_plus + fy_minus) / 2.0
        fy_w = fy_minus - fy_plus

    # print(fx_c,fy_c,fx_w,fy_w)

    return fx_c, fy_c, fx_w, fy_w

def angular2(u, z, params):
    """
    Angular spectrum method

    Args:
        u : input field
        z : propagation distance
        params : DiffractParam object       
    Returns:
        u : output field
    """
    px, py=params.get_pitch()
    wl = params.get_wavelength()
    ny, nx=u.shape[-2:]
    offset_src=params.get_src_offset()
    offset_dst=params.get_dst_offset()

    ox=offset_dst[0]-offset_src[0]
    oy=offset_dst[1]-offset_src[1]

    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)
    xx, yy = _lib.meshgrid(x, y, indexing="xy")
    dx=1.0/(nx*px)
    dy=1.0/(ny*py)
    trans = _lib.exp(1j *  2.0 * np.pi * (ox * dx + oy * dy + z * _lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2)))

    fx_c, fy_c, fx_w, fy_w = __angular_band(u.shape, z, params)
    # print(fx_c, fy_c, fx_w, fy_w)
    fx_w=fx_w*2
    fy_w=fy_w*2
    # idx_x = (xx > fx_c - fx_w) & (xx < fx_c + fx_w)
    # idx_y = (yy > fy_c - fy_w) & (yy < fy_c + fy_w)
    idx =(xx > fx_c - fx_w) & (xx < fx_c + fx_w) & (yy > fy_c - fy_w) & (yy < fy_c + fy_w)
    # trans[~idx]=0.0
    # print(x)
    xxx= _lib.where(idx, 1.0, 0.0)
    trans*=xxx
    # [~idx_y, ~idx_x]=0.0

    u=_lib.fft.fftshift(u)
    u=_lib.fft.fft2(u)
    u=_lib.fft.fftshift(u)
    u *= trans
    u=_lib.fft.fftshift(u)
    u=_lib.fft.ifft2(u)
    u=_lib.fft.fftshift(u)
    return u

def angular(u, z, params):
    px, py=params.get_pitch()
    wl = params.get_wavelength()
    ny, nx=u.shape[-2:]

    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)
    xx, yy = _lib.meshgrid(x, y, indexing="xy")
   
    dx=1.0/(nx*px)
    dy=1.0/(ny*py)
    
    trans =_lib.exp(1j * 2.0 * _lib.pi * z * _lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2))
        
    u=_lib.fft.fftshift(u)
    u=_lib.fft.fft2(u)
    u=_lib.fft.fftshift(u)

    u = u*trans
    u=_lib.fft.fftshift(u)
    u=_lib.fft.ifft2(u)
    u=_lib.fft.fftshift(u)
    return u

##
## Fresnel diffraction (single FFT)
##

def fresnel_single(u, z, params):
    px,py=params.get_pitch()
    wl=params.get_wavelength()
    ny,nx=u.shape[-2:]
    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)
    xx, yy =_lib.meshgrid(x, y, indexing="xy")
    trans =_lib.exp(1j * np.pi * ((xx*px)**2+(yy*py)**2) / (wl * z)) 
    u = u.astype(_lib.complex64)
    u *= trans
    u=_lib.fft.fftshift(u)
    u=_lib.fft.fft2(u)
    u=_lib.fft.fftshift(u)
    
    return u
##
## Fresnel diffraction (single FFT)
##

def fresnel_transfer(u, z, params):
    px,py=params.get_pitch()
    wl=params.get_wavelength()
    ny,nx=u.shape[-2:]
    dx=1.0/(px*nx)
    dy=1.0/(py*ny)
    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)
    xx, yy = _lib.meshgrid(x, y, indexing="xy")
    trans = _lib.exp(-1j * np.pi * z * wl * ((xx*dx)**2+(yy*dy)**2)) 
    u = u.astype(np.complex64)
    u=_lib.fft.fftshift(u)
    u=_lib.fft.fft2(u)
    u=_lib.fft.fftshift(u)
    u*=trans
    u=_lib.fft.fftshift(u)    
    u=_lib.fft.ifft2(u)
    u=_lib.fft.fftshift(u)
    
    return u

##
## ARSS Fresnel
##
def arss_fresnel_band_range(shape, z, params):
    # ny, nx = shape[-2:]
    wl = params.get_wavelength()
    spx, spy = params.get_src_pitch()
    dpx, dpy = params.get_dst_pitch()
    src_ox, src_oy = params.get_src_offset()
    dst_ox, dst_oy = params.get_dst_offset()
    ox =src_ox +dst_ox
    oy = src_oy + dst_oy
    sx1 = spx / dpx
    sy1 = spy / dpy
    h1x = (wl * np.abs(z) / (2.0 * sx1 * dpx * dpx))
    h1y = (wl * np.abs(z) / (2.0 * sy1 * dpy * dpy))
    return h1x, h1y

def arss_fresnel_aper(src, z, params):
    ny, nx = src.shape[-2:]
    nx_2 = nx // 2
    ny_2 = ny // 2
    _NxNy = 1.0 / (nx * ny)

    wl = params.get_wavelength()
    spx, spy = params.get_src_pitch()
    dpx, dpy = params.get_dst_pitch()
    sox, soy = params.get_src_offset()
    dox, doy = params.get_dst_offset()
    
    sx = spx / dpx 
    sy = spy / dpy
    ox = -(sox - dox)
    oy = (soy - doy)
    p_lz = np.pi / (wl * z)
    

    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)

    xx, yy = _lib.meshgrid(x*dpx, y*dpy, indexing="xy")
    
    ph = p_lz * (((sx * sx - sx) * xx * xx - 2 * sx * ox * xx) + \
                    ((sy * sy - sy) * yy * yy - 2 * sy * oy * yy))
    src *= _lib.exp(1j*ph)

    return src

def arss_fresnel_imp(shape, z, params):
    ny, nx = shape[-2:]
    nx_2 = nx // 2
    ny_2 = ny // 2
    # _NxNy = 1.0 / (nx * ny)

    wl = params.get_wavelength()
    spx, spy = params.get_src_pitch()
    dpx, dpy = params.get_dst_pitch()

    # sox, soy = self.get_src_offset()
    # dox, doy = self.get_dst_offset()

    sx = spx / dpx
    sy = spy / dpy
    p_lz = np.pi / (wl * z)

    h1x, h1y = arss_fresnel_band_range(shape, z, params)       
    h1x=int(h1x)
    h1y=int(h1y)

    imp=_lib.zeros(shape, _lib.complex64)
    # imp=_lib.zeros_like()
    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)
    xx, yy = _lib.meshgrid(x*dpx, y*dpy, indexing="xy")
    ph=p_lz * (sx * xx * xx + sy * yy * yy)
    imp = _lib.exp(1j*ph)

    mask=_lib.zeros(shape, np.complex64)
    
    if(h1x > nx_2):
        h1x= nx_2
    
    if(h1y > ny_2):
        h1y= ny_2

    mask[ny_2-h1y : ny_2+h1y, nx_2-h1x : nx_2+h1x ] = 1.0      

    imp*=mask

    return imp

def arss_fresnel_coeff(src, z, params):
    ny, nx = src.shape[-2:]
    nx_2 = nx // 2
    ny_2 = ny // 2
    _NxNy = 1.0 / (nx * ny)

    wl = params.get_wavelength()
    wn = 2.0 * np.pi / wl
    spx, spy = params.get_src_pitch()
    dpx, dpy = params.get_dst_pitch()
    sox, soy = params.get_src_offset()
    dox, doy = params.get_dst_offset()
    sx = spx / dpx
    sy = spy / dpy
    ox = -(sox - dox)
    oy = (soy - doy)
    p_lz = np.pi / (wl * z)
    x = _lib.arange(-(nx//2), (nx+1)//2)
    y = _lib.arange(-(ny//2), (ny+1)//2)
    xx, yy = _lib.meshgrid(x*dpx, y*dpy, indexing="xy")
    ph = p_lz * (((1 - sx) * xx * xx + 2 * ox * xx + ox * ox) + \
                ((1 - sy) * yy * yy + 2 * oy * yy + oy * oy)) + wn * z - np.pi / 2
    
    src*=_lib.exp(1j*ph)
    return src

def arss_fresnel(src, z, params):

    src=arss_fresnel_aper(src,z, params)

    u=_lib.fft.fftshift(src)
    u=_lib.fft.fft2(u)
    u=_lib.fft.fftshift(u)
    imp = arss_fresnel_imp(src.shape,z, params)
    imp=_lib.fft.fftshift(imp)
    imp=_lib.fft.fft2(imp)
    imp=_lib.fft.fftshift(imp)
    u*=imp
    u=_lib.fft.fftshift(u)
    u=_lib.fft.ifft2(u)
    u=_lib.fft.fftshift(u)
    u=arss_fresnel_coeff(u,z,params)
    return u

### Affine angular spectrum method

from scipy.interpolate import interpn

def interpolation(src, old_coords, new_coords, method="linear"):
    """
    Interpolates the source array `src` from `old_coords` to `new_coords`.
    Args:
        src (ndarray): The source array to be interpolated.
        old_coords (tuple): The coordinates of the source array.
        new_coords (ndarray): The new coordinates for interpolation.
        method (str): Interpolation method, e.g., 'linear', 'nearest', etc.
    Returns:
        ndarray: The interpolated array.
    """
    ny, nx = src.shape[-2:]
    new_coords =  _lib.stack([new_coords[0], new_coords[1]], axis=-1).reshape(-1, 2)
    interpolated_data = interpn(old_coords, src, new_coords, method=method, bounds_error=False, fill_value=0)
    return interpolated_data.reshape(ny, nx)
     


def angular_affine(src, params, affine):
    ny, nx = src.shape[-2:]
    wl = params.get_wavelength()
    px, py = params.get_pitch()
    up = 1.0 / (nx*px)
    vp = 1.0 / (ny*py)
    _wl = 1.0 / wl
    _wl2 = 1.0 / (wl*wl)
    nxh = nx // 2
    nyh = ny // 2
    a11=affine[0, 0]
    a12=affine[0, 1]
    a13=affine[0, 2]
    a21=affine[1, 0]
    a22=affine[1, 1]
    a23=affine[1, 2]

    a1122_1221 = a11*a22 - a12*a21
    a1223_1322 = a12*a23 - a13*a22
    a1321_1123 = a13*a21 - a11*a23

    x = _lib.arange(nx)
    y = _lib.arange(ny)
    xx, yy = _lib.meshgrid(x, y, indexing="xy")
    u = (xx - nxh)*up
    v = (yy - nyh)*vp

    w = _lib.sqrt(_wl2 - u*u - v*v)
    w_wl = w - _wl
    u_new = a11*u + a12*v + a13*(w_wl)
    v_new = a21*u + a22*v + a23*(w_wl)
    um =(u_new / up) + nxh
    vm =(v_new / vp) + nyh
    
    aff=interpolation(src, (y,x), (vm,um), method='linear')
    # coords =  _lib.stack([vm, um], axis=-1).reshape(-1, 2)
    # aff = interpn((y,x), a, coords, method='linear', bounds_error=False, fill_value=0)
    # aff = aff.reshape(ny, nx)

    J = a1122_1221 + ((a1223_1322)*u + (a1321_1123)*v) / w

    return aff*J

    

class Params:
    __wl = 633e-9
    __src_pp = np.array((10e-6,10e-6))
    __dst_pp = np.array((10e-6,10e-6))
    __src_offset = np.array((0.0, 0.0))
    __dst_offset = np.array((0.0, 0.0))

    def __init__(self):
        None

    def __init__(self, wl=633e-9, src_pitch =np.array((10e-6,10e-6)), dst_pitch=np.array((10e-6,10e-6)), src_offset=np.array((0e-6,0e-6)), dst_offset=np.array((0e-6,0e-6))):
        self.__wl=wl
        self.__src_pp=src_pitch
        self.__dst_pp=dst_pitch
        self.__src_offset=src_offset
        self.__dst_offset=dst_offset        


    def set_wavelength(self, wl):
        self.__wl=wl

    def get_wavelength(self):
        return self.__wl

    def set_pitch(self, pp):
        self.__src_pp=pp
        self.__dst_pp=pp

    def set_src_pitch(self, pp):
        self.__src_pp=pp

    def set_dst_pitch(self, pp):
        self.__dst_pp=pp

    
    def set_offset(self, offset):
        self.__src_offset=offset

    def set_src_offset(self, offset):
        self.__src_offset=offset

    def set_dst_offset(self, offset):
        self.__dst_offset=offset

    def get_pitch(self):
        return self.__src_pp

    def get_src_pitch(self):
        return self.__src_pp

    def get_dst_pitch(self):
        return self.__dst_pp 

    def get_offset(self):
        return self.__src_offset

    def get_src_offset(self):
        return self.__src_offset

    def get_dst_offset(self):
        return self.__dst_offset



class Diffract:
    # # _wl=633e-9
    # # _pp=(10e-6,10e-6)
    # _wl = 633e-9
    # _src_pp = (10e-6,10e-6)
    # _dst_pp = (10e-6,10e-6)
    # _src_offset = (0.0, 0.0)
    # _dst_offset = (0.0, 0.0)
    # _lib = np    

    def __init__(self):
        None

    def __init__(self, lib=np):
        self._lib = lib
        None

    # def set_wavelength(self, wl):
    #     self._wl=wl

    # def get_wavelength(self):
    #     return self._wl

    # def set_pitch(self, pp):
    #     self._src_pp=pp
    #     self._dst_pp=pp

    # def set_src_pitch(self, pp):
    #     self._src_pp=pp

    # def set_dst_pitch(self, pp):
    #     self._dst_pp=pp

    
    # def set_offset(self, offset):
    #     self._src_offset=offset

    # def set_src_offset(self, offset):
    #     self._src_offset=offset

    # def set_dst_offset(self, offset):
    #     self._dst_offset=offset

    # def get_pitch(self):
    #     return self._src_pp

    # def get_src_pitch(self):
    #     return self._src_pp

    # def get_dst_pitch(self):
    #     return self._dst_pp 

    # def get_offset(self):
    #     return self._src_offset

    # def get_src_offset(self):
    #     return self._src_offset

    # def get_dst_offset(self):
    #     return self._dst_offset


    def _arange(self, start, stop):
        return self._lib.arange(start, stop)
        # return self._lib.arange(start, stop, device="cuda")

    ##
    def angular_transfer(self, shape, z):
        px, py=self.get_pitch()
        wl = self.get_wavelength()
        ny, nx = shape[-2:]
        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)
        xx, yy = self._lib.meshgrid(x, y, indexing="xy")
        dx=1.0/(nx*px)
        dy=1.0/(ny*py)
        trans = self._lib.exp(1j * 2.0 * _lib.pi * z * self._lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2))
        return trans

    ## 
    def prop_2fft_transfer(self, u, transfer):
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.fft2(u)
        u=self._lib.fft.fftshift(u)
        u *= transfer
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.ifft2(u)
        u=self._lib.fft.fftshift(u)
        return u


    ##
    ## Angular spectrum method
    ##

    def __angular_band(self, shape, z, params):
        wl = self.get_wavelength()
        ny, nx = shape[-2:]

        pitch_src=params.get_src_pitch()
        offset_src=params.get_src_offset()
        offset_dst=params.get_dst_offset()

        ox=offset_dst[0]-offset_src[0]
        oy=offset_dst[1]-offset_src[1]
        sx=nx*pitch_src[0]
        sy=ny*pitch_src[1]
        fx=1.0/sx
        fy=1.0/sy

        def __freq_lim(offset,wl,f,z):
            a = 1.0 / (offset + 1.0 / (2.0 * f))
            b = z * z * a * a + 1.0
            return 1.0 / (wl * np.sqrt(b))
        
        fx_plus = int(__freq_lim(ox, wl, +fx, z) / fx)
        fx_minus = int(__freq_lim(ox, wl, -fx, z) / fx)
        fy_plus = int(__freq_lim(oy, wl, +fy, z) / fy)
        fy_minus = int(__freq_lim(oy, wl, -fy, z) / fy)

        fx_c=fy_c=0
        fx_w=fy_w=0

        if (ox > sx):
            fx_c = (fx_plus + fx_minus) / 2.0
            fx_w = fx_plus - fx_minus
        elif (ox >= -sx and ox < sx): 
            fx_c = (fx_plus - fx_minus) / 2.0
            fx_w = fx_plus + fx_minus
        else:
            fx_c = -(fx_plus + fx_minus) / 2.0
            fx_w = fx_minus - fx_plus

        if (oy > sy):
            fy_c = (fy_plus + fy_minus) / 2.0
            fy_w = fy_plus - fy_minus
        elif (oy >= -sy and oy < sy):
            fy_c = (fy_plus - fy_minus) / 2.0
            fy_w = fy_plus + fy_minus
        else:
            fy_c = -(fy_plus + fy_minus) / 2.0
            fy_w = fy_minus - fy_plus

        # print(fx_c,fy_c,fx_w,fy_w)

        return fx_c, fy_c, fx_w, fy_w

    def angular2(self, u, z, params):
        """
        Angular spectrum method

        Args:
            u : input field
            z : propagation distance
            params : DiffractParam object       
        Returns:
            u : output field
        """
        px, py=params.get_pitch()
        wl = params.get_wavelength()
        ny, nx=u.shape[-2:]
        offset_src=params.get_src_offset()
        offset_dst=params.get_dst_offset()

        ox=offset_dst[0]-offset_src[0]
        oy=offset_dst[1]-offset_src[1]

        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)
        xx, yy = self._lib.meshgrid(x, y, indexing="xy")
        dx=1.0/(nx*px)
        dy=1.0/(ny*py)
        trans = self._lib.exp(1j *  2.0 * _lib.pi * (ox * dx + oy * dy + z * self._lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2)))

        fx_c, fy_c, fx_w, fy_w = self.__angular_band(u.shape, z, params)
        # print(fx_c, fy_c, fx_w, fy_w)
        fx_w=fx_w*2
        fy_w=fy_w*2
        # idx_x = (xx > fx_c - fx_w) & (xx < fx_c + fx_w)
        # idx_y = (yy > fy_c - fy_w) & (yy < fy_c + fy_w)
        idx =(xx > fx_c - fx_w) & (xx < fx_c + fx_w) & (yy > fy_c - fy_w) & (yy < fy_c + fy_w)
        # trans[~idx]=0.0
        # print(x)
        xxx= self._lib.where(idx, 1.0, 0.0)
        trans*=xxx
        # trans[~idx_y, ~idx_x]=0.0

        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.fft2(u)
        u=self._lib.fft.fftshift(u)
        u *= trans
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.ifft2(u)
        u=self._lib.fft.fftshift(u)
        return u

    def angular(self, u, z, params):
        px, py=params.get_pitch()
        wl = params.get_wavelength()
        ny, nx=u.shape[-2:]
        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)
        xx, yy = self._lib.meshgrid(x, y, indexing="xy")
        dx=1.0/(nx*px)
        dy=1.0/(ny*py)
        trans = self._lib.exp(1j * 2.0 * _lib.pi * z * self._lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2))
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.fft2(u)
        u=self._lib.fft.fftshift(u)
        u *= trans
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.ifft2(u)
        u=self._lib.fft.fftshift(u)
        return u
    
    ##
    ## Fresnel diffraction (single FFT)
    ##
    
    def fresnel_single(self, u, z):
        px,py=self.get_pitch()
        wl=self.get_wavelength()
        ny,nx=u.shape[-2:]
        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)
        xx, yy = self._lib.meshgrid(x, y, indexing="xy")
        trans = self._lib.exp(1j * _lib.pi * ((xx*px)**2+(yy*py)**2) / (wl * z)) 
        u = u.astype(self._lib.complex64)
        u *= trans
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.fft2(u)
        u=self._lib.fft.fftshift(u)
        
        return u
    ##
    ## Fresnel diffraction (single FFT)
    ##
    
    def fresnel_transfer(self, u, z):
        px,py=self.get_pitch()
        wl=self.get_wavelength()
        ny,nx=u.shape[-2:]
        dx=1.0/(px*nx)
        dy=1.0/(py*ny)
        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)
        xx, yy = self._lib.meshgrid(x, y, indexing="xy")
        trans = self._lib.exp(-1j * _lib.pi * z * wl * ((xx*dx)**2+(yy*dy)**2)) 
        u = u.astype(np.complex64)
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.fft2(u)
        u=self._lib.fft.fftshift(u)
        u*=trans
        u=self._lib.fft.fftshift(u)    
        u=self._lib.fft.ifft2(u)
        u=self._lib.fft.fftshift(u)
        
        return u
    
    ##
    ## ARSS Fresnel
    ##
    def arss_fresnel_band_range(self, shape, z):
        
        wl = self.get_wavelength()
        spx, spy = self.get_src_pitch()
        dpx, dpy = self.get_dst_pitch()
        src_ox, src_oy = self.get_src_offset()
        dst_ox, dst_oy = self.get_dst_offset()
        ox =src_ox +dst_ox
        oy = src_oy + dst_oy
        sx1 = spx / dpx
        sy1 = spy / dpy
        h1x = (wl * np.abs(z) / (2.0 * sx1 * dpx * dpx))
        h1y = (wl * np.abs(z) / (2.0 * sy1 * dpy * dpy))
        return h1x, h1y
    
    def arss_fresnel_aper(self, src, z):
        ny, nx = src.shape[-2:]
        nx_2 = nx // 2
        ny_2 = ny // 2
        _NxNy = 1.0 / (nx * ny)

        wl = self.get_wavelength()
        spx, spy = self.get_src_pitch()
        dpx, dpy = self.get_dst_pitch()
        sox, soy = self.get_src_offset()
        dox, doy = self.get_dst_offset()
        
        sx = spx / dpx 
        sy = spy / dpy
        ox = -(sox - dox)
        oy = (soy - doy)
        p_lz = _lib.pi / (wl * z)
        

        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)

        xx, yy = self._lib.meshgrid(x*dpx, y*dpy, indexing="xy")
      
        ph = p_lz * (((sx * sx - sx) * xx * xx - 2 * sx * ox * xx) + \
                     ((sy * sy - sy) * yy * yy - 2 * sy * oy * yy))
        src *= self._lib.exp(1j*ph)

        return src
    
    def arss_fresnel_imp(self, shape, z):
        ny, nx = shape[-2:]
        nx_2 = nx // 2
        ny_2 = ny // 2
        # _NxNy = 1.0 / (nx * ny)

        wl = self.get_wavelength()
        spx, spy = self.get_src_pitch()
        dpx, dpy = self.get_dst_pitch()

        # sox, soy = self.get_src_offset()
        # dox, doy = self.get_dst_offset()

        sx = spx / dpx
        sy = spy / dpy
        p_lz = _lib.pi / (wl * z)

        h1x, h1y = self.arss_fresnel_band_range(shape, z)       
        h1x=int(h1x)
        h1y=int(h1y)

        imp=self._lib.zeros(shape, np.complex64)
        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)
        xx, yy = self._lib.meshgrid(x*dpx, y*dpy, indexing="xy")
        ph=p_lz * (sx * xx * xx + sy * yy * yy)
        imp = self._lib.exp(1j*ph)

        mask=self._lib.zeros(shape, np.complex64)
        
        if(h1x > nx_2):
            h1x= nx_2
        
        if(h1y > ny_2):
            h1y= ny_2

        mask[ny_2-h1y : ny_2+h1y, nx_2-h1x : nx_2+h1x ] = 1.0      

        imp*=mask

        return imp
    
    def arss_fresnel_coeff(self, src, z):
        ny, nx = src.shape[-2:]
        nx_2 = nx // 2
        ny_2 = ny // 2
        _NxNy = 1.0 / (nx * ny)

        wl = self.get_wavelength()
        wn = 2.0 * _lib.pi / wl
        spx, spy = self.get_src_pitch()
        dpx, dpy = self.get_dst_pitch()
        sox, soy = self.get_src_offset()
        dox, doy = self.get_dst_offset()
        sx = spx / dpx
        sy = spy / dpy
        ox = -(sox - dox)
        oy = (soy - doy)
        p_lz = _lib.pi / (wl * z)
        x = self._arange(-(nx//2), (nx+1)//2)
        y = self._arange(-(ny//2), (ny+1)//2)
        xx, yy = self._lib.meshgrid(x*dpx, y*dpy, indexing="xy")
        ph = p_lz * (((1 - sx) * xx * xx + 2 * ox * xx + ox * ox) + \
                    ((1 - sy) * yy * yy + 2 * oy * yy + oy * oy)) + wn * z - _lib.pi / 2
        
        src*=self._lib.exp(1j*ph)
        return src
    
    def arss_fresnel(self, src, z):

        src=self.arss_fresnel_aper(src,z)

        u=self._lib.fft.fftshift(src)
        u=self._lib.fft.fft2(u)
        u=self._lib.fft.fftshift(u)
        imp = self.arss_fresnel_imp(src.shape,z)
        imp=self._lib.fft.fftshift(imp)
        imp=self._lib.fft.fft2(imp)
        imp=self._lib.fft.fftshift(imp)
        u*=imp
        u=self._lib.fft.fftshift(u)
        u=self._lib.fft.ifft2(u)
        u=self._lib.fft.fftshift(u)
        u=self.arss_fresnel_coeff(u,z)
        return u


# class Diffract:
#     # _wl=633e-9
#     # _pp=(10e-6,10e-6)
#     _wl = 633e-9
#     _src_pp = (10e-6,10e-6)
#     _dst_pp = (10e-6,10e-6)
#     _src_offset = (0.0, 0.0)
#     _dst_offset = (0.0, 0.0)
#     _lib = np    

#     def __init__(self):
#         None

#     def __init__(self, lib=np):
#         self._lib = lib
#         None

#     def set_wavelength(self, wl):
#         self._wl=wl

#     def get_wavelength(self):
#         return self._wl

#     def set_pitch(self, pp):
#         self._src_pp=pp
#         self._dst_pp=pp

#     def set_src_pitch(self, pp):
#         self._src_pp=pp

#     def set_dst_pitch(self, pp):
#         self._dst_pp=pp

    
#     def set_offset(self, offset):
#         self._src_offset=offset

#     def set_src_offset(self, offset):
#         self._src_offset=offset

#     def set_dst_offset(self, offset):
#         self._dst_offset=offset

#     def get_pitch(self):
#         return self._src_pp

#     def get_src_pitch(self):
#         return self._src_pp

#     def get_dst_pitch(self):
#         return self._dst_pp 

#     def get_offset(self):
#         return self._src_offset

#     def get_src_offset(self):
#         return self._src_offset

#     def get_dst_offset(self):
#         return self._dst_offset


#     ##
#     def angular_transfer(self, shape, z):
#         px, py=self.get_pitch()
#         wl = self.get_wavelength()
#         ny, nx = shape
#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)
#         xx, yy = self._lib.meshgrid(x, y, indexing="xy")
#         dx=1.0/(nx*px)
#         dy=1.0/(ny*py)
#         trans = self._lib.exp(1j * 2.0 * np.pi * z * self._lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2))
#         return trans

#     ## 
#     def prop_2fft_transfer(self, u, transfer):
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.fft2(u)
#         u=self._lib.fft.fftshift(u)
#         u *= transfer
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.ifft2(u)
#         u=self._lib.fft.fftshift(u)
#         return u


#     ##
#     ## Angular spectrum method
#     ##

#     def __angular_band(self, shape, z, params):
#         wl = self.get_wavelength()
#         ny, nx = shape

#         pitch_src=params.get_src_pitch()
#         offset_src=params.get_src_offset()
#         offset_dst=params.get_dst_offset()

#         ox=offset_dst[0]-offset_src[0]
#         oy=offset_dst[1]-offset_src[1]
#         sx=nx*pitch_src[0]
#         sy=ny*pitch_src[1]
#         fx=1.0/sx
#         fy=1.0/sy

#         def __freq_lim(offset,wl,f,z):
#             a = 1.0 / (offset + 1.0 / (2.0 * f))
#             b = z * z * a * a + 1.0
#             return 1.0 / (wl * np.sqrt(b))
        
#         fx_plus = int(__freq_lim(ox, wl, +fx, z) / fx)
#         fx_minus = int(__freq_lim(ox, wl, -fx, z) / fx)
#         fy_plus = int(__freq_lim(oy, wl, +fy, z) / fy)
#         fy_minus = int(__freq_lim(oy, wl, -fy, z) / fy)

#         fx_c=fy_c=0
#         fx_w=fy_w=0

#         if (ox > sx):
#             fx_c = (fx_plus + fx_minus) / 2.0
#             fx_w = fx_plus - fx_minus
#         elif (ox >= -sx and ox < sx): 
#             fx_c = (fx_plus - fx_minus) / 2.0
#             fx_w = fx_plus + fx_minus
#         else:
#             fx_c = -(fx_plus + fx_minus) / 2.0
#             fx_w = fx_minus - fx_plus

#         if (oy > sy):
#             fy_c = (fy_plus + fy_minus) / 2.0
#             fy_w = fy_plus - fy_minus
#         elif (oy >= -sy and oy < sy):
#             fy_c = (fy_plus - fy_minus) / 2.0
#             fy_w = fy_plus + fy_minus
#         else:
#             fy_c = -(fy_plus + fy_minus) / 2.0
#             fy_w = fy_minus - fy_plus

#         # print(fx_c,fy_c,fx_w,fy_w)

#         return fx_c, fy_c, fx_w, fy_w

#     def angular2(self, u, z, params):
#         """
#         Angular spectrum method

#         Args:
#             u : input field
#             z : propagation distance
#             params : DiffractParam object       
#         Returns:
#             u : output field
#         """
#         px, py=self.get_pitch()
#         wl = self.get_wavelength()
#         ny, nx=u.shape
#         offset_src=params.get_src_offset()
#         offset_dst=params.get_dst_offset()

#         ox=offset_dst[0]-offset_src[0]
#         oy=offset_dst[1]-offset_src[1]

#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)
#         xx, yy = self._lib.meshgrid(x, y, indexing="xy")
#         dx=1.0/(nx*px)
#         dy=1.0/(ny*py)
#         trans = self._lib.exp(1j *  2.0 * np.pi * (ox * dx + oy * dy + z * self._lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2)))

#         fx_c, fy_c, fx_w, fy_w = self.__angular_band(u.shape, z, params)
#         # print(fx_c, fy_c, fx_w, fy_w)
#         fx_w=fx_w*2
#         fy_w=fy_w*2
#         # idx_x = (xx > fx_c - fx_w) & (xx < fx_c + fx_w)
#         # idx_y = (yy > fy_c - fy_w) & (yy < fy_c + fy_w)
#         idx =(xx > fx_c - fx_w) & (xx < fx_c + fx_w) & (yy > fy_c - fy_w) & (yy < fy_c + fy_w)
#         # trans[~idx]=0.0
#         # print(x)
#         xxx= self._lib.where(idx, 1.0, 0.0)
#         trans*=xxx
#         # trans[~idx_y, ~idx_x]=0.0

#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.fft2(u)
#         u=self._lib.fft.fftshift(u)
#         u *= trans
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.ifft2(u)
#         u=self._lib.fft.fftshift(u)
#         return u

#     def angular(self, u, z):
#         px, py=self.get_pitch()
#         wl = self.get_wavelength()
#         ny, nx=u.shape
#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)
#         xx, yy = self._lib.meshgrid(x, y, indexing="xy")
#         dx=1.0/(nx*px)
#         dy=1.0/(ny*py)
#         trans = self._lib.exp(1j * 2.0 * np.pi * z * self._lib.sqrt((1.0/wl)**2 - (xx*dx)**2-(yy*dy)**2))
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.fft2(u)
#         u=self._lib.fft.fftshift(u)
#         u *= trans
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.ifft2(u)
#         u=self._lib.fft.fftshift(u)
#         return u
    
#     ##
#     ## Fresnel diffraction (single FFT)
#     ##
    
#     def fresnel_single(self, u, z):
#         px,py=self.get_pitch()
#         wl=self.get_wavelength()
#         ny,nx=u.shape
#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)
#         xx, yy = self._lib.meshgrid(x, y, indexing="xy")
#         trans = self._lib.exp(1j * np.pi * ((xx*px)**2+(yy*py)**2) / (wl * z)) 
#         u = u.astype(self._lib.complex64)
#         u *= trans
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.fft2(u)
#         u=self._lib.fft.fftshift(u)
        
#         return u
#     ##
#     ## Fresnel diffraction (single FFT)
#     ##
    
#     def fresnel_transfer(self, u, z):
#         px,py=self.get_pitch()
#         wl=self.get_wavelength()
#         ny,nx=u.shape
#         dx=1.0/(px*nx)
#         dy=1.0/(py*ny)
#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)
#         xx, yy = self._lib.meshgrid(x, y, indexing="xy")
#         trans = self._lib.exp(-1j * np.pi * z * wl * ((xx*dx)**2+(yy*dy)**2)) 
#         u = u.astype(np.complex64)
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.fft2(u)
#         u=self._lib.fft.fftshift(u)
#         u*=trans
#         u=self._lib.fft.fftshift(u)    
#         u=self._lib.fft.ifft2(u)
#         u=self._lib.fft.fftshift(u)
        
#         return u
    
#     ##
#     ## ARSS Fresnel
#     ##
#     def arss_fresnel_band_range(self, shape, z):
#         ny, nx = shape
#         wl = self.get_wavelength()
#         spx, spy = self.get_src_pitch()
#         dpx, dpy = self.get_dst_pitch()
#         src_ox, src_oy = self.get_src_offset()
#         dst_ox, dst_oy = self.get_dst_offset()
#         ox =src_ox +dst_ox
#         oy = src_oy + dst_oy
#         sx1 = spx / dpx
#         sy1 = spy / dpy
#         h1x = (wl * np.abs(z) / (2.0 * sx1 * dpx * dpx))
#         h1y = (wl * np.abs(z) / (2.0 * sy1 * dpy * dpy))
#         return h1x, h1y
    
#     def arss_fresnel_aper(self, src, z):
#         ny, nx = src.shape
#         nx_2 = nx // 2
#         ny_2 = ny // 2
#         _NxNy = 1.0 / (nx * ny)

#         wl = self.get_wavelength()
#         spx, spy = self.get_src_pitch()
#         dpx, dpy = self.get_dst_pitch()
#         sox, soy = self.get_src_offset()
#         dox, doy = self.get_dst_offset()
        
#         sx = spx / dpx 
#         sy = spy / dpy
#         ox = -(sox - dox)
#         oy = (soy - doy)
#         p_lz = np.pi / (wl * z)
        

#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)

#         xx, yy = self._lib.meshgrid(x*dpx, y*dpy, indexing="xy")
      
#         ph = p_lz * (((sx * sx - sx) * xx * xx - 2 * sx * ox * xx) + \
#                      ((sy * sy - sy) * yy * yy - 2 * sy * oy * yy))
#         src *= self._lib.exp(1j*ph)

#         return src
    
#     def arss_fresnel_imp(self, shape, z):
#         ny, nx = shape
#         nx_2 = nx // 2
#         ny_2 = ny // 2
#         # _NxNy = 1.0 / (nx * ny)

#         wl = self.get_wavelength()
#         spx, spy = self.get_src_pitch()
#         dpx, dpy = self.get_dst_pitch()

#         # sox, soy = self.get_src_offset()
#         # dox, doy = self.get_dst_offset()

#         sx = spx / dpx
#         sy = spy / dpy
#         p_lz = np.pi / (wl * z)

#         h1x, h1y = self.arss_fresnel_band_range(shape, z)       
#         h1x=int(h1x)
#         h1y=int(h1y)

#         imp=self._lib.zeros(shape, np.complex64)
#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)
#         xx, yy = self._lib.meshgrid(x*dpx, y*dpy, indexing="xy")
#         ph=p_lz * (sx * xx * xx + sy * yy * yy)
#         imp = self._lib.exp(1j*ph)

#         mask=self._lib.zeros(shape, np.complex64)
        
#         if(h1x > nx_2):
#             h1x= nx_2
        
#         if(h1y > ny_2):
#             h1y= ny_2

#         mask[ny_2-h1y : ny_2+h1y, nx_2-h1x : nx_2+h1x ] = 1.0      

#         imp*=mask

#         return imp
    
#     def arss_fresnel_coeff(self, src, z):
#         ny, nx = src.shape
#         nx_2 = nx // 2
#         ny_2 = ny // 2
#         _NxNy = 1.0 / (nx * ny)

#         wl = self.get_wavelength()
#         wn = 2.0 * np.pi / wl
#         spx, spy = self.get_src_pitch()
#         dpx, dpy = self.get_dst_pitch()
#         sox, soy = self.get_src_offset()
#         dox, doy = self.get_dst_offset()
#         sx = spx / dpx
#         sy = spy / dpy
#         ox = -(sox - dox)
#         oy = (soy - doy)
#         p_lz = np.pi / (wl * z)
#         x = self._lib.arange(-(nx//2), (nx+1)//2)
#         y = self._lib.arange(-(ny//2), (ny+1)//2)
#         xx, yy = self._lib.meshgrid(x*dpx, y*dpy, indexing="xy")
#         ph = p_lz * (((1 - sx) * xx * xx + 2 * ox * xx + ox * ox) + \
#                     ((1 - sy) * yy * yy + 2 * oy * yy + oy * oy)) + wn * z - np.pi / 2
        
#         src*=self._lib.exp(1j*ph)
#         return src
    
#     def arss_fresnel(self, src, z):

#         src=self.arss_fresnel_aper(src,z)

#         u=self._lib.fft.fftshift(src)
#         u=self._lib.fft.fft2(u)
#         u=self._lib.fft.fftshift(u)
#         imp = self.arss_fresnel_imp(src.shape,z)
#         imp=self._lib.fft.fftshift(imp)
#         imp=self._lib.fft.fft2(imp)
#         imp=self._lib.fft.fftshift(imp)
#         u*=imp
#         u=self._lib.fft.fftshift(u)
#         u=self._lib.fft.ifft2(u)
#         u=self._lib.fft.fftshift(u)
#         u=self.arss_fresnel_coeff(u,z)
#         return u
