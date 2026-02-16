from .darcy_1d import Darcy1DDataset, Darcy1DConfig
from .poisson_1d import Poisson1DDataset

def build_dataset(cfg):

    if cfg["data"]["dataset"] == "darcy":
        dcfg = Darcy1DConfig(**cfg["data"])
        return Darcy1DDataset(dcfg)

    elif cfg["data"]["dataset"] == "poisson":
        return Poisson1DDataset(
            path=cfg["data"]["path"],
            split=cfg["data"]["split"],
            device=cfg["data"].get("device", "cpu")
        )

    else:
        raise ValueError("Unknown dataset")
