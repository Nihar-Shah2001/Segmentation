"""Two-stage prediction: classify each leaf, then segment the diseased ones."""

import pandas as pd
import torch

from leafseg.models import predict_labels, predict_masks
from leafseg.rle import encode_mask

HEALTHY = "Healthy"


@torch.no_grad()
def predict_submission(classifier, segmenter, loader, ids, device) -> pd.DataFrame:
    """Return a submission table; ``loader`` must yield images in ``ids`` order."""
    classifier.to(device).eval()
    segmenter.to(device).eval()
    labels, encodings = [], []
    for images in loader:
        images = images.to(device)
        diseased = predict_labels(classifier(images)).squeeze(1).bool()
        batch = [HEALTHY] * len(images)
        if diseased.any():
            masks = predict_masks(segmenter(images[diseased])).squeeze(1).cpu().numpy()
            for i, mask in zip(diseased.nonzero().flatten().tolist(), masks):
                # A diseased leaf with an empty mask keeps label 1.
                batch[i] = encode_mask(mask) or HEALTHY
        labels += diseased.int().tolist()
        encodings += batch
    return pd.DataFrame(
        {"id": ids, "binary_pred": labels, "segmentation_pred": encodings}
    )
