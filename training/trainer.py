import torch
from torch.utils.data import DataLoader
from .metrics import mse, relative_l2
from .wandb_utils import log_metrics

def train_model(model, train_dataset, val_dataset, pde, cfg, device):

    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"].get("weight_decay", 0.0)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False
    )

    best_val = float("inf")

    for epoch in range(cfg["training"]["epochs"]):

        # ================= TRAIN =================
        model.train()
        train_data_loss = 0
        train_phys_loss = 0
        train_rel = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            pred = model(x)

            data_loss = mse(pred, y)
            data_loss.backward()
            optimizer.step()

            phys_loss = torch.mean(pde.residual(x, pred) ** 2)
            rel = relative_l2(pred, y)

            train_data_loss += data_loss.item()
            train_phys_loss += phys_loss.item()
            train_rel += rel.item()

        # ================= VAL =================
        model.eval()
        val_data_loss = 0
        val_phys_loss = 0
        val_rel = 0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)

                val_data_loss += mse(pred, y).item()
                val_phys_loss += torch.mean(pde.residual(x, pred)**2).item()
                val_rel += relative_l2(pred, y).item()

        log_metrics({
            "epoch": epoch,
            "train/data_loss": train_data_loss,
            "train/physics_loss": train_phys_loss,
            "train/rel_l2": train_rel,
            "val/data_loss": val_data_loss,
            "val/physics_loss": val_phys_loss,
            "val/rel_l2": val_rel,
        })

        if val_data_loss < best_val:
            best_val = val_data_loss
            torch.save(model.state_dict(), "best_model.pt")

    return model
