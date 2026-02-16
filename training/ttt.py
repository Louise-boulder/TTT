import torch
from copy import deepcopy
from torch.utils.data import DataLoader
from .metrics import relative_l2
from .wandb_utils import log_metrics

def ttt_adapt(model, dataset, pde, cfg, device):

    adapted = deepcopy(model).to(device)
    adapted.train()

    optimizer = torch.optim.Adam(
        adapted.parameters(),
        lr=cfg["ttt"]["lr"]
    )

    # Build loader
    if cfg["ttt"].get("batch_size") is None:
        loader = [(dataset.inputs.to(device), dataset.targets.to(device))]
    else:
        loader = DataLoader(
            dataset,
            batch_size=cfg["ttt"]["batch_size"],
            shuffle=False
        )

    # ================= ZERO-SHOT =================
    with torch.no_grad():
        x_all = dataset.inputs.to(device)
        y_all = dataset.targets.to(device)
        pred0 = adapted(x_all)
        rel0 = relative_l2(pred0, y_all)
        phys0 = torch.mean(pde.residual(x_all, pred0)**2)

    log_metrics({
        "shift/zero_shot_rel_l2": rel0.item(),
        "shift/zero_shot_physics_loss": phys0.item()
    })

    # ================= ADAPT =================
    for step in range(cfg["ttt"]["steps"]):

        optimizer.zero_grad()
        total_phys = 0

        for x, _ in loader:
            x = x.to(device)
            pred = adapted(x)
            loss = torch.mean(pde.residual(x, pred)**2)
            loss.backward()
            total_phys += loss.item()

        optimizer.step()

        log_metrics({
            "ttt/step": step,
            "ttt/physics_loss": total_phys
        })

        if total_phys < cfg["ttt"]["tolerance"]:
            break

    # ================= FINAL =================
    adapted.eval()
    with torch.no_grad():
        pred = adapted(x_all)
        rel_final = relative_l2(pred, y_all)
        phys_final = torch.mean(pde.residual(x_all, pred)**2)

    log_metrics({
        "shift/adapted_rel_l2": rel_final.item(),
        "shift/adapted_physics_loss": phys_final.item(),
        "shift/improvement_rel_l2": rel0.item() - rel_final.item()
    })

    return adapted
