from torch import Tensor

from .mnist import get_dataloaders as get_mnist_dataloaders, get_stats as get_mnist_stats, get_datasets as get_mnist_datasets, denormalize as denormalize_mnist
from .cifar10 import get_dataloaders as get_cifar10_dataloaders, get_stats as get_cifar10_stats, get_datasets as get_cifar10_datasets, denormalize as denormalize_cifar10
from .imagenet import get_dataloaders as get_imagenet_dataloaders, get_stats as get_imagenet_stats, get_datasets as get_imagenet_datasets, denormalize as denormalize_imagenet

from .config import DataConfig
from torch.utils.data import DataLoader, Dataset

# The dataset registry
DATASET_REGISTRY = {
    "mnist": (get_mnist_dataloaders, get_mnist_stats, get_mnist_datasets, denormalize_mnist),
    "cifar10": (get_cifar10_dataloaders, get_cifar10_stats, get_cifar10_datasets, denormalize_cifar10),
    "imagenet256": (get_imagenet_dataloaders, get_imagenet_stats, get_imagenet_datasets, denormalize_imagenet),
}

def verify_dataset(cfg_name: str) -> None:
    if cfg_name not in DATASET_REGISTRY:
        raise ValueError(f"Dataset {cfg_name} is not supported. Available datasets are: {list(DATASET_REGISTRY.keys())}")

def get_dataloaders(cfg: DataConfig) -> DataLoader:
    print(f"Loading dataset: {cfg.name}")

    verify_dataset(cfg.name)
    
    dataloader_fn = DATASET_REGISTRY[cfg.name][0]

    return dataloader_fn(cfg)


def get_stats(cfg: DataConfig) -> tuple:
    verify_dataset(cfg.name)
    return DATASET_REGISTRY[cfg.name][1]()


def get_datasets(cfg: DataConfig) -> Dataset:
    verify_dataset(cfg.name)
    print(f"Loading dataset: {cfg.name}")

    dataset_fn = DATASET_REGISTRY[cfg.name][2]
    
    return dataset_fn(cfg)

def denormalize(cfg: DataConfig, x: Tensor) -> Tensor:
    verify_dataset(cfg.name)
    return DATASET_REGISTRY[cfg.name][3](x)