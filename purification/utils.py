import os
import torch


def save_checkpoint(model, optimizer, epoch, path, val_loss=None, val_acc=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "val_acc": val_acc,
    }, path)

    print(f"[saved] {path} | epoch={epoch}")

def load_checkpoint(model, optimizer, path, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    model.train()  # see note below
    print(f"[loaded] {path}")
    return (
        model,
        optimizer,
        checkpoint["epoch"],
        checkpoint.get("val_loss"),
        checkpoint.get("val_acc"),
    )


def print_metrics(title, metrics: dict):
    print(f"\n=== {title} ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<24s}: {v:.4f}")
        else:
            print(f"  {k:<24s}: {v}")
    print()


def build_optimizer(name, params, lr, weight_decay):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
    raise ValueError(f"unknown optimizer: {name}")


def build_scheduler(name, optimizer, patience, factor, num_epochs):
    name = (name or "none").lower()
    if name == "none":
        return None
    if name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=patience, factor=factor)
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    raise ValueError(f"unknown lr_scheduler: {name}")


class EarlyStopper:
    def __init__(self, patience, mode="min"):
        self.patience = patience
        self.mode = mode
        self.best = None
        self.bad_epochs = 0

    def step(self, value):
        """Returns True if training should stop."""
        improved = (
            self.best is None
            or (self.mode == "min" and value < self.best)
            or (self.mode == "max" and value > self.best)
        )
        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience
