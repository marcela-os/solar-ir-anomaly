"""Image transforms for training and evaluation."""
from torchvision import transforms


def build_transforms(img_size: list[int], train: bool) -> transforms.Compose:
    """Build the image transform pipeline and add augmentations when train is True."""
    common = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]

    augment = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness = 0.2, contrast = 0.2)
    ]
    if train:
        return transforms.Compose(augment + common)
    else:
        return transforms.Compose(common)