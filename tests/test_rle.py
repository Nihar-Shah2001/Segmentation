import numpy as np

from leafseg.rle import decode_mask, encode_mask


def test_known_encoding_is_column_major_and_repeated_per_channel():
    mask = np.array([[0, 1, 0], [0, 1, 0]])
    assert encode_mask(mask) == "3 2 9 2 15 2"


def test_empty_mask():
    assert encode_mask(np.zeros((4, 4))) == ""
    assert not decode_mask("", 4, 4).any()


def test_round_trip_non_square():
    mask = np.random.default_rng(0).integers(0, 2, (7, 5))
    np.testing.assert_array_equal(decode_mask(encode_mask(mask), 7, 5), mask)


def test_full_mask_merges_runs_across_channels():
    mask = np.ones((3, 2))
    assert encode_mask(mask) == "1 18"
    np.testing.assert_array_equal(decode_mask("1 18", 3, 2), mask)
