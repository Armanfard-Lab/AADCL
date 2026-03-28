import numpy as np
import torch
import torchaudio
from .mel_spec import MelSpec

def fade(y, sr=16000):
  shape_var = np.random.randint(0,5)
  if shape_var == 0:
    shape = 'exponential'
  elif shape_var == 1:
    shape = 'logarithmic'
  elif shape_var == 2:
    shape = 'half_sine'
  elif shape_var == 3:
    shape = 'quarter_sine'
  else:
    shape = 'linear'

  L_in = np.random.randint(0, int(y.shape[0]/2))
  L_out = np.random.randint(0, int(y.shape[0]/2))

  y_fade = torchaudio.transforms.Fade(fade_in_len=L_in, fade_out_len=L_out, fade_shape=shape)(y)
  S = MelSpec(y_fade, sr)
  return S
