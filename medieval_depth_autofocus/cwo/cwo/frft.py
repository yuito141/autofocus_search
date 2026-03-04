# Fractional Fourier transforms
# (c) Tomoyoshi Shimobaba, 2025-
import numpy as np


def frft(u, p):
    # Javier García, David Mas, and Rainer G. Dorsch,
    # "Fractional-Fourier-transform calculation through the fast-Fourier-transform algorithm,"
    # Appl. Opt. 35, 7013-7018 (1996)

    ny, nx = u.shape
    xx = np.arange(-(nx//2), (nx+1)//2)
    yy = np.arange(-(ny//2), (ny+1)//2)
    x, y = np.meshgrid(xx, yy, indexing="xy")

    ph = -np.pi / nx * np.tan(p * np.pi / 4.0) * x * x - np.pi / ny* np.tan(p * np.pi / 4.0) * y * y
    u *= np.exp(1j * ph)
    u=np.fft.fftshift(u)
    u=np.fft.fft2(u)
    u=np.fft.fftshift(u)

    ph = -np.pi / nx * np.sin(p * np.pi / 2.0) * x * x - np.pi / ny* np.sin(p * np.pi / 2.0) * y * y
    u *= np.exp(1j * ph)
    u=np.fft.fftshift(u)
    u=np.fft.ifft2(u)
    u=np.fft.fftshift(u)

    ph = -np.pi / nx * np.tan(p * np.pi / 4.0) * x * x - np.pi / ny* np.tan(p * np.pi / 4.0) * y * y
    u *= np.exp(1j * ph)

    return u


#  void frft(cwo::Ary<cwo::complex>& src, double p) {
#         /*
#          Javier García, David Mas, and Rainer G. Dorsch,
#          "Fractional-Fourier-transform calculation through the fast-Fourier-transform algorithm,"
#          Appl. Opt. 35, 7013-7018 (1996)
#         */


#         cwo::Ary<cwo::complex> tmp;
#         tmp = src;

#       //  src.expand(tmp, src.get_shape() * 2);

#         auto shape = tmp.get_shape();
#         auto nx = shape(0);
#         auto ny = shape(1);
#         auto _size = 1.0/tmp.get_size();

#         auto ptr = tmp.get_buffer();
#         for (int i = 0; i < ny; ++i) {
#             for (int j = 0; j < nx; ++j) {
#                 auto idx = j + i * nx;
#                 auto m = (j - nx / 2.0);
#                 auto n = (i - ny / 2.0);
#                 auto ph =   -CWO_PI / nx * std::tan(p * CWO_PI / 4.0) * m * m 
#                             -CWO_PI / ny * std::tan(p * CWO_PI / 4.0) * n * n;
#                 auto expi = cwo::make_expi(ph);
#                 ptr[idx] *= expi;
#             }
#         }

#         cwo::fft::fftshift(tmp, tmp);
#         cwo::fft::fft(tmp, tmp);
#         cwo::fft::fftshift(tmp, tmp);


#         for (int i = 0; i < ny; ++i) {
#             for (int j = 0; j < nx; ++j) {
#                 auto idx = j + i * nx;
#                 auto m = (j - nx / 2);
#                 auto n = (i - ny / 2);
#                 auto ph =   -CWO_PI / nx * std::sin(p * CWO_PI / 2.0) * m * m 
#                             -CWO_PI / ny * std::sin(p * CWO_PI / 2.0) * n * n;
#                 auto expi = cwo::make_expi(ph);
#                 expi *= _size; 
#                 ptr[idx] *= expi;
#             }
#         }

#         cwo::fft::fftshift(tmp, tmp);
#         cwo::fft::ifft(tmp, tmp);
#         cwo::fft::fftshift(tmp, tmp);
#     //    src *= 1.0 / tmp.get_size();

#         // ptr = a.get_buffer();
#         for (int i = 0; i < ny; ++i) {
#             for (int j = 0; j < nx; ++j) {
#                 auto idx = j + i * nx;
#                 auto m = (j - nx / 2);
#                 auto n = (i - ny / 2);
#                 auto ph =   -CWO_PI / nx * std::tan(p * CWO_PI / 4.0) * m * m 
#                             -CWO_PI / ny * std::tan(p * CWO_PI / 4.0) * n * n;
#                 auto expi = cwo::make_expi(ph);
#                 ptr[idx] *= expi;
#             }
#         }

#         src = tmp;
#       //   tmp.expand(src, src.get_shape());


#     }