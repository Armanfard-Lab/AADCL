import torch
from torch.utils.data import DataLoader, ConcatDataset
from .data_loader import audiodir, MIMII


def train_test(machine='Pump', id=0, train_size=0.75):
  dir_normal, label_normal = audiodir(machine, id)
  dir_abnormal, label_abnormal = audiodir(machine, id, Data='abnormal')

  dataset_normal = MIMII(dir_normal, label_normal)
  dataset_abnormal = MIMII(dir_abnormal, label_abnormal)

  n_train = int(len(dataset_normal) * train_size)
  n_test = len(dataset_normal) - n_train
  train_dataset, test_normal_dataset = torch.utils.data.random_split(
      dataset_normal, [n_train, n_test]
  )

  test_dataset = ConcatDataset([test_normal_dataset, dataset_abnormal])

  Train = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, drop_last=True)
  Test = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)

  print(f"Machine: {machine}, ID: {id}")
  print(f"  Normal samples: {len(dataset_normal)} (train: {n_train}, test: {n_test})")
  print(f"  Abnormal samples: {len(dataset_abnormal)}")
  print(f"  Total test: {len(test_dataset)}")

  return Train, Test
