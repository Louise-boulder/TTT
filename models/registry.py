from .fno import build_fno1d, build_fno2d, build_fno3d

def build_model(cfg):

    model_type = cfg["model"]["type"]

    if model_type == "fno1d":
        return build_fno1d(**cfg["model"]["params"])

    elif model_type == "fno2d":
        return build_fno2d(**cfg["model"]["params"])

    elif model_type == "fno3d":
        return build_fno3d(**cfg["model"]["params"])

    else:
        raise ValueError(f"Unknown model type: {model_type}")
