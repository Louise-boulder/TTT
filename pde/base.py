from abc import ABC, abstractmethod
import torch

class BasePDE(ABC):
    @abstractmethod
    def residual(self, inputs: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        """
        Returns residual tensor (B, spatial...)
        """
        pass
