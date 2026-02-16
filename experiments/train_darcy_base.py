import torch

from data.darcy_1d import Darcy1DDataset, Darcy1DConfig
from models.registry import build_model
from pde.darcy_physics import Darcy1DPhysics
from training.trainer import train_model
from training.wandb_utils import init_wandb, finish, watch_model


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --------------------------------------------------
    # Training length scale
    # --------------------------------------------------
    length_scale_train = 0.1

    # --------------------------------------------------
    # Dataset (generate at 1024, downsample to 256)
    # --------------------------------------------------
    cfg_data = Darcy1DConfig(
        num_samples=4096,
        N=1024,
        N_target=256,
        prior="rbf",
        length_scale_id=length_scale_train,
        ood=False,
        device=device,
    )

    dataset = Darcy1DDataset(cfg_data)

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    # --------------------------------------------------
    # Model config
    # --------------------------------------------------
    model_cfg = {
        "wandb": {
            "project": "darcy-lengthscale-study",
            "name": "darcy_base_fno_8x256_m64",
            "mode": "online",   # "offline" or "disabled" also valid
        },
        "model": {
            "type": "fno1d",
            "params": {
                "modes": 64,
                "width": 256,
                "n_layers": 8,
                "in_channels": 1,
                "out_channels": 1,
                "use_grid": True,
                "grid_min": 0.0,
                "grid_max": 1.0,
            }
        },
        "training": {
            "batch_size": 32,
            "epochs": 100,
            "lr": 1e-3,
            "weight_decay": 0.0,
        },
        "data": {
            "length_scale_train": length_scale_train,
            "resolution": 256,
        }
    }

    # --------------------------------------------------
    # Initialise wandb
    # --------------------------------------------------
    init_wandb(model_cfg)

    # --------------------------------------------------
    # Build model
    # --------------------------------------------------
    model = build_model(model_cfg)
    model.to(device)

    # Optional: log gradients and parameters
    watch_model(model)

    pde = Darcy1DPhysics(L=1.0)

    # --------------------------------------------------
    # Train
    # --------------------------------------------------
    train_model(
        model,
        train_dataset,
        val_dataset,
        pde,
        model_cfg,
        device,
    )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------
    torch.save(model.state_dict(), "darcy_base_model.pt")
    print("Base model saved.")

    # --------------------------------------------------
    # Close wandb
    # --------------------------------------------------
    finish()


if __name__ == "__main__":
    main()
