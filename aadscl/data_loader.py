import os
import torch
import torchaudio
from torch.utils.data import Dataset


def audiodir(machine, id=0, Data='normal', base_dir=None):
  '''
  Find the audio directory
  Inputs:
  machine: Name of the machine (valve/slider/fan/pump)
  id: ID of the machine (0,2,4,6)
  base_dir: Base directory of the dataset

  Outputs:
  dir: List of data addresses
  label: List of labels (0 -> normal, 1 -> abnormal)
  '''
  if base_dir is None:
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

  # Support both structures: machine/id_XX/normal and machine/normal
  id_dir = os.path.join(base_dir, machine, 'id_' + str(format(id, '02d')))
  flat_dir = os.path.join(base_dir, machine)

  if os.path.isdir(id_dir):
    normaldir = os.path.join(id_dir, 'normal')
    abnormaldir = os.path.join(id_dir, 'abnormal')
  else:
    normaldir = os.path.join(flat_dir, 'normal')
    abnormaldir = os.path.join(flat_dir, 'abnormal')

  if not os.path.isdir(normaldir):
    raise FileNotFoundError(f"Normal data directory not found: {normaldir}")
  if not os.path.isdir(abnormaldir):
    raise FileNotFoundError(f"Abnormal data directory not found: {abnormaldir}")

  dirs = []
  label = []
  if Data == 'normal':
    file_list = sorted(os.listdir(normaldir))
    for i in file_list:
      if i.endswith('.wav'):
        dir_address = os.path.join(normaldir, i)
        dirs.append(dir_address)
        label.append(0)
  else:
    file_list = sorted(os.listdir(abnormaldir))
    for i in file_list:
      if i.endswith('.wav'):
        dir_address = os.path.join(abnormaldir, i)
        dirs.append(dir_address)
        label.append(1)

  return dirs, label


class MIMII(Dataset):
    def __init__(self, data_dir, labels):
        self.labels = labels
        self.data_dir = data_dir

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        path = self.data_dir[idx]
        x, sr = torchaudio.load(path)
        if x.numel() == 0:
            raise ValueError(f"Empty audio file: {path}")
        x = x.mean(axis=0)
        y = self.labels[idx]
        return x, y
