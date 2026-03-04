import numpy as np

def four_steps(holograms):
    """ Four steps phase shifting algorithm 
    Args:
        holograms: list of 4 holograms with 0pi, pi/2, pi, 3pi/2 phase shifts 
    Returns:
        retrieved complex field
    """ 
    return (holograms[0]-holograms[2])+1j*(holograms[1]-holograms[3])



