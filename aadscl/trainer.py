import numpy as np
import torch
from pytorch_metric_learning import losses
from .networks.resnet18 import resnet18
from .networks.projection_head import Projection
from .networks.linear_classifier import LinCLS
from .utils import apply_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def trainer(Train, f=None, g=None, CLS=None, NTXent=None, CELoss=None,
            num_epochs=400, verbosity=1, pretrain=False, save_path="state_dict_model.pt"):
  if f is None:
    f = resnet18().to(device)
  if g is None:
    g = Projection(hidden_dim=256).to(device)
  if CLS is None:
    CLS = LinCLS().to(device)
  if NTXent is None:
    NTXent = losses.NTXentLoss(temperature=0.07)
  if CELoss is None:
    CELoss = torch.nn.CrossEntropyLoss()

  if not pretrain:
    optimizer = torch.optim.Adam([
                    {'params': f.parameters()},
                    {'params': g.parameters()},
                    {'params': CLS.parameters(),}
                ], lr=1e-2)

    for epoch in range(num_epochs):
      f.train()
      g.train()
      CLS.train()
      epoch_loss = 0
      num_batch = 0
      for train_features, train_labels in Train:
        X, Y = apply_transform(train_features, train_labels)
        optimizer.zero_grad()
        X = X.to(device)
        Y = Y.to(device)
        Y_NTXent = torch.arange(X.shape[0])
        Y_NTXent[int(X.shape[0]/2):] = Y_NTXent[0:int(X.shape[0]/2)]
        h = f(X)
        z = g(h)
        cls_pred = CLS(h)
        loss = NTXent(z, Y_NTXent) + 0.1 * CELoss(cls_pred, Y.long())

        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        num_batch += 1
      if verbosity > 0:
        print("epoch : {}/{}, loss = {:.6f}".format(epoch + 1, num_epochs, epoch_loss / num_batch))

    # Save model after training
    torch.save(f.state_dict(), save_path)
    print(f"Model saved to {save_path}")
  else:
    PATH = save_path
    f.load_state_dict(torch.load(PATH, map_location=device, weights_only=True))
    print(f"Model loaded from {PATH}")

  return f, g, CLS
