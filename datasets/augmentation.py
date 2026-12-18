import numpy as np

import torch
import torch.nn as nn

from torchvision import transforms

from .dataset import (
    DATASET_CONFIG,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


class StrongAugmentation(nn.Module):
    def __init__(
        self,
        dataset_name,
        wavelet_probability=0.5,
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.1,
        grayscale_probability=0.2,
    ):
        super().__init__()

        if dataset_name not in DATASET_CONFIG:
            raise ValueError(
                f"Unsupported dataset: {dataset_name}"
            )

        self.dataset_name = dataset_name

        self.normalization = DATASET_CONFIG[
            dataset_name
        ]["normalization"]

        self.wavelet_probability = wavelet_probability

        self.register_buffer(
            "mean",
            torch.as_tensor(
                IMAGENET_MEAN,
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.as_tensor(
                IMAGENET_STD,
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

        self.color_augmentation = transforms.Compose([
            transforms.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
            ),

            transforms.RandomGrayscale(
                p=grayscale_probability,
            ),
        ])

    def to_unit_range(self, x):

        if self.normalization == "imagenet":
            x = x * self.std + self.mean

        elif self.normalization == "raw":
            pass

        else:
            raise ValueError(
                f"Unsupported normalization: "
                f"{self.normalization}"
            )

        x = x / 255.0

        return x.clamp(0.0, 1.0)

    def restore_normalization(self, x):
        x = x * 255.0

        if self.normalization == "imagenet":
            x = (x - self.mean) / self.std

        elif self.normalization == "raw":
            pass

        else:
            raise ValueError(
                f"Unsupported normalization: "
                f"{self.normalization}"
            )

        return x

    def forward(self, x, dwt):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                "Expected input shape [B, 3, H, W]."
            )

        x = self.to_unit_range(x)
        if np.random.rand() < self.wavelet_probability:
            x = dwt(x)

        else:
            x = self.color_augmentation(x)
        x = self.restore_normalization(x)

        return x