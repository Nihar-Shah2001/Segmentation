"""Run-length encoding in the format used by the competition.

Pixels are numbered from 1 in column-major order. The competition encodes each
mask as an RGB image, so the single-channel mask is repeated three times and
pixel numbers run up to 3 * height * width.
"""

import numpy as np

CHANNELS = 3


def encode_mask(mask: np.ndarray) -> str:
    """Encode a binary (height, width) mask; an empty mask gives ``""``."""
    pixels = np.tile((np.asarray(mask) != 0).T.flatten(), CHANNELS).astype(np.int8)
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def decode_mask(rle: str, height: int = 256, width: int = 256) -> np.ndarray:
    """Decode a run-length string to a (height, width) uint8 mask."""
    values = np.array(rle.split(), dtype=int)
    flat = np.zeros(CHANNELS * height * width, dtype=np.uint8)
    for start, length in zip(values[::2] - 1, values[1::2]):
        flat[start : start + length] = 1
    return flat[: height * width].reshape(width, height).T
