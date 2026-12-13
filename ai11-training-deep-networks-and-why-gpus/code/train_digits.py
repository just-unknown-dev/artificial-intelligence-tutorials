# AI11 hands-on: a real PyTorch training loop on handwritten digits: shuffled mini-batches, epochs, Adam,
# dropout (on while training, off to evaluate), and keeping the best epoch's weights (early stopping).
# Data: the 1,797 handwritten digits bundled with scikit-learn (UCI, CC BY 4.0), so there's nothing to download.
# Run:  python train_digits.py      (needs: pip install torch scikit-learn)

import copy

import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)                  # 8 x 8 images, ink 0-16, scaled to 0-1 below
X_train, X_test, y_train, y_test = train_test_split(X / 16, y, test_size=0.25, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=0)
X_train, X_val, X_test = (torch.tensor(a, dtype=torch.float32) for a in (X_train, X_val, X_test))
y_train, y_val, y_test = (torch.tensor(a) for a in (y_train, y_val, y_test))

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Dropout(0.2),
                      nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 10))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()
print(f"{len(X_train)} training images, {sum(p.numel() for p in model.parameters()):,} knobs")

scores = []
for epoch in range(1, 21):                           # an epoch: one pass over all the training images
    model.train()                                    # dropout on
    total = 0.0
    for batch in torch.randperm(len(X_train)).split(32):    # shuffle, then mini-batches of 32
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[batch]), y_train[batch])
        loss.backward()
        optimizer.step()                             # one step (iteration) per mini-batch
        total += loss.item() * len(batch)
    model.eval()                                     # dropout off
    with torch.no_grad():
        scores.append((model(X_val).argmax(1) == y_val).float().mean().item())
    if scores[-1] == max(scores):                    # the best epoch so far: keep a copy of its weights
        best, best_epoch = copy.deepcopy(model.state_dict()), epoch
    if epoch % 5 == 0:
        print(f"epoch {epoch}: training loss {total / len(X_train):.4f}, validation accuracy {scores[-1]:.1%}")

model.load_state_dict(best)                          # early stopping: go back to the best epoch
with torch.no_grad():
    test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()
print(f"best epoch: {best_epoch} (validation {max(scores):.1%}); test accuracy: {test_acc:.1%}")
