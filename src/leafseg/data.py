"""Datasets for the leaf images.

A training image is 512x256: the leaf on the left half, its mask on the right.
A test image is the leaf alone, 256x256.
"""

from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def load_image(path: Path):
    """Read an image as a float (3, height, width) tensor in [0, 1]."""
    with Image.open(path) as image:
        return to_tensor(image.convert("RGB"))


def load_split(data_dir: Path, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``train.csv`` 80/20, stratified by the healthy/diseased label."""
    labels = pd.read_csv(Path(data_dir) / "train.csv")
    return train_test_split(
        labels, test_size=0.2, stratify=labels["binary_pred"], random_state=seed
    )


class LeafClassificationDataset(Dataset):
    """Leaf half of each training image, with its 0/1 disease label."""

    def __init__(self, labels: pd.DataFrame, image_dir: Path):
        self.ids = labels["id"].tolist()
        self.labels = labels["binary_pred"].tolist()
        self.image_dir = Path(image_dir)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        image = load_image(self.image_dir / self.ids[idx])
        return image[:, :, : image.shape[2] // 2], self.labels[idx]


class LeafSegmentationDataset(Dataset):
    """Leaf half of each training image, with the mask half as the target."""

    def __init__(self, labels: pd.DataFrame, image_dir: Path):
        self.ids = labels["id"].tolist()
        self.image_dir = Path(image_dir)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        image = load_image(self.image_dir / self.ids[idx])
        middle = image.shape[2] // 2
        return image[:, :, :middle], image[:1, :, middle:]


class LeafTestDataset(Dataset):
    """Test images in the order given by ``ids``."""

    def __init__(self, ids: list[str], image_dir: Path):
        self.ids = list(ids)
        self.image_dir = Path(image_dir)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return load_image(self.image_dir / self.ids[idx])
