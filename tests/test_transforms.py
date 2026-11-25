"""Tests for the image transforms."""

from PIL import Image

from solar_ir.data.transforms import build_transforms


def make_fake_image():
    """Build a black grayscale image of 24 x 40 pixels, like the real data."""
    return Image.new("L", (24, 40))

def test_eval_output_shape():
    """Without augmentations the output has 3 channels and size 160 x 96."""
    transform = build_transforms([160, 96], train=False)
    tensor = transform(make_fake_image())
    assert tensor.shape == (3, 160, 96)

def test_train_output_shape():
    """With augmentations the output has 3 channels and size 160 x 96."""
    transform = build_transforms([160, 96], train=True)
    tensor = transform(make_fake_image())
    assert tensor.shape == (3, 160, 96)
