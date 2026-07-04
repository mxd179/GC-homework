import argparse
import glob
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from patchnet import PatchNet

class PatchDataset(Dataset):
    def __init__(self, root):
        self.files = sorted(glob.glob(os.path.join(root, "*.npz")))

        if len(self.files) == 0:
            raise ValueError(f"no .npz files found in {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        data = np.load(self.files[index])

        x = data["x"].astype(np.float32)
        y = data["y"].astype(np.int64)

        return torch.from_numpy(x), torch.from_numpy(y)

def compute_accuracy(logits, labels):
    pred = logits.argmax(dim=-1)
    correct = (pred == labels).float().mean()
    return correct.item()

def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_acc = 0.0
    total_count = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, 2),
            y.reshape(-1),
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = x.shape[0]
        total_loss += loss.item() * batch_size
        total_acc += compute_accuracy(logits, y) * batch_size
        total_count += batch_size

    return total_loss / total_count, total_acc / total_count

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    total_count = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, 2),
            y.reshape(-1),
        )

        batch_size = x.shape[0]
        total_loss += loss.item() * batch_size
        total_acc += compute_accuracy(logits, y) * batch_size
        total_count += batch_size

    return total_loss / total_count, total_acc / total_count

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset_patches")
    parser.add_argument("--out_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train_set = PatchDataset(os.path.join(args.data_dir, "train"))
    val_set = PatchDataset(os.path.join(args.data_dir, "val"))

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    model = PatchNet().to(args.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            args.device,
        )

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            args.device,
        )

        scheduler.step()

        print(
            f"epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        latest_path = os.path.join(args.out_dir, "patchnet_latest.pth")
        torch.save(model.state_dict(), latest_path)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(args.out_dir, "patchnet_best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"    [OK] saved best model: {best_path}")

    print(f"[DONE] best val acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()