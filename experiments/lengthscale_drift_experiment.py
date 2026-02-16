import torch
import numpy as np
from copy import deepcopy

from data.darcy_1d import Darcy1DDataset, Darcy1DConfig
from models.registry import build_model
from pde.darcy_physics import Darcy1DPhysics
from training.ttt import ttt_adapt
from training.metrics import relative_l2
from training.wandb_utils import init_wandb, log_metrics, finish

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Base training length scale
length_scale_train = 0.1

# Drift grid
length_scales = np.linspace(0.02, 0.2, 10)

# Load pretrained base model
base_model_cfg = {
    "model": {
        "type": "fno1d",
        "params": {
            "modes": 64,
            "width": 256,
            "n_layers": 8,
            "in_channels": 1,
            "out_channels": 1,
        }
    }
}

base_model = build_model(base_model_cfg)
base_model.load_state_dict(torch.load("darcy_base_model.pt", map_location=device))
base_model.to(device)

pde = Darcy1DPhysics()

results = []

for ls in length_scales:

    print(f"\n--- Length scale: {ls:.4f} ---")

    # 512 adaptation samples
    adapt_cfg = Darcy1DConfig(
        num_samples=512,
        N=1024,
        prior="rbf",
        length_scale_id=length_scale_train,
        length_scale_ood=ls,
        ood=True,
        device=device,
    )
    adapt_dataset = Darcy1DDataset(adapt_cfg)

    # 256 evaluation samples
    eval_cfg = Darcy1DConfig(
        num_samples=256,
        N=1024,
        prior="rbf",
        length_scale_id=length_scale_train,
        length_scale_ood=ls,
        ood=True,
        device=device,
        seed=999  # ensure different samples
    )
    eval_dataset = Darcy1DDataset(eval_cfg)

    model = deepcopy(base_model)

    # -------- ZERO SHOT --------
    model.eval()
    with torch.no_grad():
        x_eval = eval_dataset.inputs.to(device)
        y_eval = eval_dataset.targets.to(device)
        pred = model(x_eval)
        zero_rel = relative_l2(pred, y_eval).item()

    # -------- TTT --------
    ttt_cfg = {
        "ttt": {
            "lr": 5e-6,
            "steps": 1000,
            "tolerance": 0.0,
            "batch_size": 512,
        }
    }

    adapted_model = ttt_adapt(
        model,
        adapt_dataset,
        pde,
        ttt_cfg,
        device,
    )

    # -------- EVALUATE AFTER TTT --------
    adapted_model.eval()
    with torch.no_grad():
        pred = adapted_model(x_eval)
        adapted_rel = relative_l2(pred, y_eval).item()

    results.append((ls, zero_rel, adapted_rel))

    print(f"Zero-shot rel L2: {zero_rel:.6f}")
    print(f"Adapted rel L2:   {adapted_rel:.6f}")

# Save results
np.save("lengthscale_results.npy", results)
print("Experiment complete.")
