import numpy as np
import pytest
from app.input_quality import validate_pixels, validate_volume


@pytest.mark.parametrize("pixels", [[], np.zeros((32, 32)), np.ones((32, 32)), [0, np.nan], [0, np.inf]])
def test_invalid_pixels(pixels):
    with pytest.raises(ValueError):
        validate_pixels(pixels)


def test_valid_pixels():
    validate_pixels(np.arange(1024).reshape(32, 32))


@pytest.mark.parametrize("volume", [np.zeros((3, 3, 3)), np.arange(9).reshape(3, 3), np.arange(9).reshape(1, 3, 3), np.pad(np.ones((2, 2, 2)), 1)])
def test_invalid_volume(volume):
    with pytest.raises(ValueError):
        validate_volume(volume)


def test_valid_volume():
    validate_volume(np.arange(27).reshape(3, 3, 3))
