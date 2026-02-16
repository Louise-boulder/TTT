import torch

def mse(pred, target):
    return torch.mean((pred - target) ** 2)

def relative_l2(pred, target):
    num = torch.norm(pred - target)
    den = torch.norm(target) + 1e-12
    return num / den
