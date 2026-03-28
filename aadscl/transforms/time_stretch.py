import numpy as np
import torch
import librosa
from .mel_spec import MelSpec

def time_stretch(y, R_min=0.5, R_max=2, sr=16000):
  R = np.random.uniform(R_min, R_max)
  y_stretch = librosa.effects.time_stretch(y=y.detach().numpy(), rate=R)
  # Resample back to original length
  y_stretch = librosa.resample(y_stretch, orig_sr=int(sr*R), target_sr=sr)
  y_stretch = torch.from_numpy(y_stretch.copy())
  S = MelSpec(y_stretch.float(), sr)
  return S
