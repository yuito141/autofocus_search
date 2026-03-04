# Tomoyoshi Shimobaba 2024-

import numpy as np
import scipy

# Li's Fresnel integral
# Junchang Li, Chongguang Li, and Agnès Delmas,
# "Calculation of diffraction patterns on a spatial surface," J. Opt. Soc. Am. A 24, 1950-1954 (2007)

def li_fresnel_s(x):
    boundary = 1.4142135623730950488016887242097
    s=0.0
    sign = 1.0
    if x < 0.0:
        sign = +1.0
        x = x * -1.0
    else:
        sign = -1.0

    if x > boundary:
        s = 0.5 - (1.0 - 0.049 * np.exp(-2.0 * (x - boundary))) / (np.pi * x) * \
            np.cos(np.pi * x * x / 2.0)
    else:
        s = x * np.sin(0.5567 * np.exp(-1.0 * (1.5545 * x - 1.9941) * (1.5545 * x - 1.9941)))
    
    return s * sign

def li_fresnel_c(x):
  c=0.0
  sign = 1.0
  if x < 0.0:
      sign = +1.0
      x = x * -1.0
  else:
      sign = -1.0
  
  if x > 1.0:
      c = 0.5 + (1.0 - 0.121 * np.exp(-2.0 * (x - 1.0))) / (np.pi * x) * \
         np.sin(np.pi * x * x / 2.0)
  else:
      c = x * np.cos(0.6855 * x * x)
  
  return c * sign
  


  # mielenz's method
  #     @article{mielenz1997computation,
  #   title={Computation of Fresnel integrals},
  #   author={Mielenz, Klaus D},
  #   journal={Journal of research of the National Institute of Standards and Technology},
  #   volume={102},
  #   number={3},
  #   pages={363},
  #   year={1997},
  #   publisher={National Institute of Standards and Technology}
  # }
  # @article{sandoval2018approximation,
  #   title={Approximation of Fresnel integrals with applications to diffraction problems},
  #   author={Sandoval-Hernandez, M and Vazquez-Leal, H and Hernandez-Martinez, L and Filobello-Nino, UA and Jimenez-Fernandez, VM and Herrera-May, AL and Castaneda-Sheissa, R and Ambrosio-Lazaro, RC and Diaz-Arango, G},
  #   journal={Mathematical Problems in Engineering},
  #   volume={2018},
  #   year={2018},
  #   publisher={Hindawi}
  # }

def mielenz_fresnel_c(x):
    s=0.0
    sign=1.0
    if (x < 0.0):
        x *= -1.0
        sign = -1.0
    
    xx = x * x
    xxx = xx * x
    sin2 = np.sin(np.pi/2 * xx)
    cos2 = np.cos(np.pi/2 * xx)
    s = 0.5 + (1.0+0.926*x)/(2.0+1.792*x+3.104*xx) * sin2 - 1.0/(2.0+4.142*x+3.492*xx+6.67*xxx)*cos2

    return s * sign


def mielenz_fresnel_s(x):
    s=0.0
    sign = 1.0
    if (x < 0.0):
        x *= -1.0
        sign = -1.0
    
    xx = x * x
    xxx = xx * x
    sin2 = np.sin(np.pi/2 * xx)
    cos2 = np.cos(np.pi/2 * xx)
    s = 0.5 - (1.0 + 0.926 * x) / (2.0 + 1.792 * x + 3.104 * xx) * cos2 -1.0 / (2.0 + 4.142 * x + 3.492 * xx + 6.67 * xxx) * sin2

    return s * sign


#     Roy's method
#     @article{roy2009global,
#    title={Global approximation for some functions},
#    author={Roy, Dhiranjan},
#    journal={Computer Physics Communications},
#    volume={180},
#    number={8},
#    pages={1315--1337},
#    year={2009},
#    publisher={Elsevier}
#  }

#  float roy_fresnel_c(float x) {
#      float c, sign = 1.0f;
#      if (x < 0.0f) {
#          x *= -1.0f;
#          sign = -1.0f;
#      }

#      auto xx = x * x;
#      auto xxx = xx * x;
#      auto D = (1.0 + 1.57079633 * x) * (1.0 + 1.57079633 * x) + 
#          (1.57079633*x+1.79320955*xx)* (1.57079633 * x + 1.79320955 * xx);
#      auto a = 1.0 + 2.14159265 * x + 1.79320955 * xx + 1.02355742 * xxx;
#      auto b = x + 1.73920955 * xx + 1.02355742 * xxx;
     
#      auto cos2 = std::cosf(CWO_PI2 * xx);
#      auto sin2 = std::sinf(CWO_PI2 * xx);
#      c = 0.5f - 1.0 / (2.0 * D) * (a*cos2-b*sin2 - b*cos2 - a*sin2);

#      return c * sign;

#  }

#  float roy_fresnel_s(float x) {

#      float s, sign = 1.0f;
#      if (x < 0.0f) {
#          x *= -1.0f;
#          sign = -1.0f;
#      }

#      auto xx = x * x;
#      auto xxx = xx * x;
#      auto D = (1.0 + 1.57079633 * x) * (1.0 + 1.57079633 * x) +
#          (1.57079633 * x + 1.79320955 * xx) * (1.57079633 * x + 1.79320955 * xx);
#      auto a = 1.0 + 2.14159265 * x + 1.79320955 * xx + 1.02355742 * xxx;
#      auto b = x + 1.73920955 * xx + 1.02355742 * xxx;

#      auto cos2 = std::cosf(CWO_PI2 * xx);
#      auto sin2 = std::sinf(CWO_PI2 * xx);
#      s = 0.5f - 1.0 / (2.0 * D) * (a * cos2 - b * sin2 + b * cos2 + a * sin2);

#      return s * sign;

#  }


#Roy's method
#@article{roy2009global,
#title={Global approximation for some functions},
#   author={Roy, Dhiranjan},
#   journal={Computer Physics Communications},
#   volume={180},
#   number={8},
#   pages={1315--1337},
#   year={2009},
#   publisher={Elsevier}
def roy2_fresnel_c(x):
    c=0.0
    sign = 1.0
    if (x < 0.0):
        x *= -1.0
        sign = -1.0

    xx = x * x
    xxx = xx * x
    xxxx = xxx * x
    xxxxx = xxxx * x
    D = (1.0 +1.73061077 * x - 0.693594665*xx) * (1.0 + 1.73061077 * x - 0.693594665 * xx) + \
        (1.73061077 * x + 2.295258142 * xx + 0.63594665*xxx) * (1.73061077 * x + 2.295258142 * xx + 0.63594665 * xxx)
    a = 1.0 + 2.46122153 * x + 2.52880572 * xx + 1.74165919 * xxx + 0.92925894 * xxxx +  0.25746695 * xxxxx
    b = x + 1.89042521 * xx + 1.61225545 * xxx + 0.92925894*xxxx+0.25746695*xxxxx

    cos2 = np.cos(np.pi/2 * xx)
    sin2 = np.sin(np.pi/2 * xx)
    c = 0.5 - 1.0 / (2.0 * D) * (a * cos2 - b * sin2 - b * cos2 - a * sin2)

    return c * sign


def roy2_fresnel_s(x):
    s=0.0 
    sign = 1.0
    if (x < 0.0):
        x *= -1.0
        sign = -1.0
    
    xx = x * x
    xxx = xx * x
    xxxx = xxx * x
    xxxxx = xxxx * x
    D = (1.0 + 1.73061077 * x - 0.693594665 * xx) * (1.0 + 1.73061077 * x - 0.693594665 * xx) + \
        (1.73061077 * x + 2.295258142 * xx + 0.63594665 * xxx) * (1.73061077 * x + 2.295258142 * xx + 0.63594665 * xxx)
    a = 1.0 + 2.46122153 * x + 2.52880572 * xx + 1.74165919 * xxx + 0.92925894 * xxxx +  0.25746695 * xxxxx
    b = x + 1.89042521 * xx + 1.61225545 * xxx + 0.92925894 * xxxx + 0.25746695 * xxxxx

    cos2 = np.cos(np.pi/2 * xx)
    sin2 = np.sin(np.pi/2 * xx)
    s = 0.5 - 1.0 / (2.0 * D) * (a * cos2 - b * sin2 + b * cos2 + a * sin2)

    return s * sign




## Fresnel integral
def fresnel_integral(func_c, func_s, shape, wl, z, pitch, start_pos, end_pos, init_val=1.0):
    Ny, Nx = shape
    k = 2.0 * np.pi / wl
    coeff = np.sqrt(2.0 / (wl * z))
    lz = (wl * z / 2.0)
    px, py = pitch
    kz = np.exp(1j * k * z) / np.exp(1j*np.pi / 2.0) / 2.0 * init_val

    ax1 = coeff * (np.arange(Nx)-start_pos[0]) * px
    ay1 = coeff * (np.arange(Ny)-start_pos[1]) * py
    ax2 = coeff * (np.arange(Nx)-end_pos[0]) * px
    ay2 = coeff * (np.arange(Ny)-end_pos[1]) * py

    func_c_vec=np.vectorize(func_c)
    func_s_vec=np.vectorize(func_s)

    c = func_c_vec(ax2) - func_c_vec(ax1)
    s = func_s_vec(ax2) - func_s_vec(ax1)
    c1 = c + 1j*s
   
    c = func_c_vec(ay2) - func_c_vec(ay1)
    s = func_s_vec(ay2) - func_s_vec(ay1)
    c2 = c + 1j*s
    
    c1 = np.outer(c1,c2) * kz
    
    return c1

