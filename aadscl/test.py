import numpy as np
import torch
import scipy
from sklearn.metrics import roc_auc_score
from .utils import apply_transform, anomaly_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test(Test, f, Train):
  f.eval()

  # Compute mean and covariance from training data representations
  all_h = []
  with torch.no_grad():
    for X, Y in Train:
      X, Y = apply_transform(X, Y, state=1)
      X = X.to(device)
      h = f(X)
      all_h.append(h.cpu().numpy())

  all_h = np.concatenate(all_h, axis=0)
  v_mean = np.mean(all_h, axis=0)
  v_cov = np.cov(all_h.T)
  # Adaptive regularization to handle ill-conditioned covariance matrices
  reg_param = max(1e-3, 1.0 / len(all_h))
  v_cov += reg_param * np.eye(v_cov.shape[0])
  v_cov_inv = np.linalg.inv(v_cov)

  # Compute anomaly scores on test set
  y_pred = []
  y_true = []
  with torch.no_grad():
    for test_features, test_labels in Test:
      X, Y = apply_transform(test_features, test_labels, state=1)
      X = X.to(device)
      for i in range(X.shape[0]):
        x = X[i:i+1]
        h = f(x).cpu().numpy().flatten()
        y_pred.append(anomaly_score(h, v_mean, v_cov_inv))
        y_true.append(test_labels[i].item())

  y_pred = np.array(y_pred)
  y_true = np.array(y_true)

  auc = roc_auc_score(y_true, y_pred)
  print(f"AUC: {auc:.4f} ({auc*100:.2f}%)")
  return auc
