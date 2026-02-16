from torch.utils.data import Dataset
from abc import ABC, abstractmethod

class BaseDataset(Dataset, ABC):
    @abstractmethod
    def get_metadata(self) -> dict:
        pass
