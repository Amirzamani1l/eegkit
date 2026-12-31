import numpy as np
import torch
from torch import nn


class EEGNet(nn.Module):
    # Lawhern et al. 2018, small version
    def __init__(self, n_ch, n_times, n_classes=2, f1=8, d=2, f2=16, drop=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, 64), padding="same", bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, (n_ch, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(drop),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding="same", groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(drop),
        )
        with torch.no_grad():
            self.eval()
            n = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_times))).numel()
            self.train()
        self.fc = nn.Linear(n, n_classes)

    def forward(self, x):
        x = self.block2(self.block1(x))
        return self.fc(x.flatten(1))


def _norm(X):
    X = X - X.mean(axis=2, keepdims=True)
    return X / (X.std(axis=2, keepdims=True) + 1e-8)


class EEGNetClassifier:
    """same fit / predict / predict_proba as the sklearn pipeline"""

    def __init__(self, epochs=60, lr=1e-3, batch=32, device=None):
        self.epochs, self.lr, self.batch = epochs, lr, batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = None

    def fit(self, X, y, verbose=False):
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        X = torch.tensor(_norm(X), dtype=torch.float32).unsqueeze(1)
        y = torch.tensor(y_idx, dtype=torch.long)
        self.net = EEGNet(X.shape[2], X.shape[3], n_classes=len(self.classes_)).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(X))
            total = 0.0
            for i in range(0, len(X), self.batch):
                idx = perm[i:i + self.batch]
                xb, yb = X[idx].to(self.device), y[idx].to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            if verbose and ep % 10 == 0:
                print(f"epoch {ep:3d}  loss {total / len(X):.4f}")
        return self

    def predict_proba(self, X):
        self.net.eval()
        X = torch.tensor(_norm(X), dtype=torch.float32).unsqueeze(1).to(self.device)
        with torch.no_grad():
            return torch.softmax(self.net(X), dim=1).cpu().numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
