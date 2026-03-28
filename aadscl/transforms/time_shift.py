import numpy as np
import torch
from .mel_spec import MelSpec

def time_shift(y, shift_max=5, sr=16000):
  shift_rate = np.random.uniform(0, shift_max)
  shift_rate = int(shift_rate * sr)
  y_shift = np.roll(y.detach().numpy(), shift_rate)
  y_shift = torch.from_numpy(y_shift.copy())
  S = MelSpec(y_shift.float(), sr)
  return S
