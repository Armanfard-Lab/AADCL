import numpy as np
import torch
import librosa
from .mel_spec import MelSpec

def pitch_shift(y, n_steps_min=-10, n_steps_max=10, sr=16000):
  n_steps = np.random.uniform(n_steps_min, n_steps_max)
  y_pitch = librosa.effects.pitch_shift(y=y.detach().numpy(), sr=sr, n_steps=n_steps)
  y_pitch = torch.from_numpy(y_pitch.copy())
  S = MelSpec(y_pitch.float(), sr)
  return S
