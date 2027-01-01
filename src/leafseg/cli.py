"""Command line: ``leafseg train-classifier | train-segmenter | predict``."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from leafseg.data import (
    LeafClassificationDataset,
    LeafSegmentationDataset,
    LeafTestDataset,
    load_split,
)
from leafseg.inference import predict_submission
from leafseg.models import build_classifier, build_segmenter
from leafseg.training import train_classifier, train_segmenter

CLASSIFIER_FILE = "classifier.pth"
SEGMENTER_FILE = "segmenter.pth"


def _train(args, dataset_class, build, train, filename):
    torch.manual_seed(args.seed)
    train_labels, val_labels = load_split(args.data_dir, args.seed)
    image_dir = args.data_dir / "train" / "train"
    train_loader = DataLoader(
        dataset_class(train_labels, image_dir), args.batch_size, shuffle=True
    )
    val_loader = DataLoader(dataset_class(val_labels, image_dir), args.batch_size)
    model = build()
    train(model, train_loader, val_loader, args.device, epochs=args.epochs)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    path = args.model_dir / filename
    torch.save(model.state_dict(), path)
    print(f"Saved {path}")


def _train_classifier(args):
    _train(
        args,
        LeafClassificationDataset,
        build_classifier,
        train_classifier,
        CLASSIFIER_FILE,
    )


def _train_segmenter(args):
    _train(
        args, LeafSegmentationDataset, build_segmenter, train_segmenter, SEGMENTER_FILE
    )


def _load(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def _predict(args):
    ids = pd.read_csv(args.data_dir / "test.csv")["id"].tolist()
    dataset = LeafTestDataset(ids, args.data_dir / "test" / "test")
    submission = predict_submission(
        _load(build_classifier(False), args.model_dir / CLASSIFIER_FILE, args.device),
        _load(build_segmenter(False), args.model_dir / SEGMENTER_FILE, args.device),
        DataLoader(dataset, args.batch_size),
        ids,
        args.device,
    )
    submission.to_csv(args.output, index=False)
    print(f"Saved {args.output}")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=Path("data"))
    common.add_argument("--model-dir", type=Path, default=Path("models"))
    common.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )

    parser = argparse.ArgumentParser(prog="leafseg", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, epochs, batch_size in (
        ("train-classifier", _train_classifier, 20, 32),
        ("train-segmenter", _train_segmenter, 10, 16),
    ):
        command = commands.add_parser(name, parents=[common])
        command.add_argument("--epochs", type=int, default=epochs)
        command.add_argument("--batch-size", type=int, default=batch_size)
        command.add_argument("--seed", type=int, default=42)
        command.set_defaults(run=run)

    command = commands.add_parser("predict", parents=[common])
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--output", type=Path, default=Path("submission.csv"))
    command.set_defaults(run=_predict)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
