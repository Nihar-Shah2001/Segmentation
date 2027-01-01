"""Checks on synthetic data, with no downloads."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from leafseg import cli
from leafseg.data import LeafClassificationDataset, LeafSegmentationDataset
from leafseg.inference import predict_submission
from leafseg.models import build_classifier, build_segmenter

SIZE = 64


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "train/train").mkdir(parents=True)
    (tmp_path / "test/test").mkdir(parents=True)
    rows = []
    for i in range(10):
        pixels = rng.integers(0, 200, (SIZE, 2 * SIZE, 3), dtype=np.uint8)
        pixels[:, SIZE:] = 0
        if i % 2:
            pixels[:10, SIZE:] = 255
        Image.fromarray(pixels).save(tmp_path / f"train/train/{i}.png")
        rows.append({"id": f"{i}.png", "binary_pred": i % 2})
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)
    for name in "ba":
        Image.fromarray(pixels[:, :SIZE]).save(tmp_path / f"test/test/{name}.png")
    pd.DataFrame({"id": ["b.png", "a.png"]}).to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def test_datasets_split_leaf_from_mask(data_dir):
    labels = pd.read_csv(data_dir / "train.csv")
    leaf, label = LeafClassificationDataset(labels, data_dir / "train/train")[1]
    image, mask = LeafSegmentationDataset(labels, data_dir / "train/train")[1]
    assert label == 1
    assert leaf.shape == (3, SIZE, SIZE)
    assert torch.equal(leaf, image)
    assert mask.shape == (1, SIZE, SIZE)
    assert mask.sum() == 10 * SIZE


def test_only_classifier_head_is_trainable():
    model = build_classifier(pretrained=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fc.0.weight", "fc.0.bias", "fc.2.weight", "fc.2.bias"}


def test_submission_combines_both_stages():
    class Classifier(nn.Module):
        def forward(self, x):
            return x[:, :1, 0, 0] * 10 - 5

    class Segmenter(nn.Module):
        def forward(self, x):
            return x[:, 1:2]

    # Healthy, diseased with a one-pixel mask, diseased with an empty mask.
    images = torch.zeros(3, 3, 2, 2)
    images[1:, 0] = 1
    images[0, 1] = 1
    images[1, 1, 0, 1] = 1
    result = predict_submission(
        Classifier(), Segmenter(), [images], ["x", "y", "z"], "cpu"
    )
    assert result["binary_pred"].tolist() == [0, 1, 1]
    assert result["segmentation_pred"].tolist() == [
        "Healthy",
        "3 1 7 1 11 1",
        "Healthy",
    ]


def test_cli_end_to_end(data_dir, monkeypatch):
    monkeypatch.setattr(cli, "build_classifier", lambda _=True: build_classifier(False))
    monkeypatch.setattr(cli, "build_segmenter", lambda _=True: build_segmenter(False))
    common = ["--data-dir", str(data_dir), "--model-dir", str(data_dir / "models")]
    common += ["--device", "cpu", "--batch-size", "4"]
    output = data_dir / "submission.csv"
    cli.main(["train-classifier", "--epochs", "1", *common])
    cli.main(["train-segmenter", "--epochs", "1", *common])
    cli.main(["predict", "--output", str(output), *common])
    result = pd.read_csv(output)
    assert list(result) == ["id", "binary_pred", "segmentation_pred"]
    assert result["id"].tolist() == ["b.png", "a.png"]
