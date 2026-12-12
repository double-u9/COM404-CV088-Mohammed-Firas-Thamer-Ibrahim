import numpy as np
import pytest

from src.features import DESCRIPTOR_SIZE, LBP_BINS, lbp_histogram, lbp_riu2_codes, rgb_histogram, extract_descriptor


def test_constant_patch_maps_to_uniform_all_one_code():
    image = np.full((5, 5), 80, dtype=np.float32)
    codes = lbp_riu2_codes(image)
    assert codes.shape == (3, 3)
    assert np.all(codes == 8)


def test_lbp_code_is_invariant_to_strictly_increasing_intensity_change():
    image = np.arange(49, dtype=np.float32).reshape(7, 7)
    transformed = 2.5 * image + 13.0
    np.testing.assert_array_equal(lbp_riu2_codes(image), lbp_riu2_codes(transformed))


def test_histogram_dimensions_and_normalization():
    image = np.random.default_rng(5).integers(0, 256, size=(28, 28, 3), dtype=np.uint8)
    lbp = lbp_histogram(image)
    color = rgb_histogram(image)
    descriptor = extract_descriptor(image)
    assert lbp.shape == (LBP_BINS,)
    assert color.shape == (48,)
    assert descriptor.shape == (DESCRIPTOR_SIZE,)
    assert np.isclose(lbp.sum(), 1.0)
    np.testing.assert_allclose(color.reshape(3, 16).sum(axis=1), 1.0)
    assert np.all(descriptor >= 0)


def test_lbp_rejects_too_small_input():
    with pytest.raises(ValueError, match="at least 3 by 3"):
        lbp_riu2_codes(np.ones((2, 5)))
