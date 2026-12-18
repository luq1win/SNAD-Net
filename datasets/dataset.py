from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


DATASET_CONFIG = {
    "BUSI": {
        "image_ext": ".png",
        "mask_ext": ".png",
        "normalization": "imagenet",
    },
    "UDIAT": {
        "image_ext": ".png",
        "mask_ext": ".png",
        "normalization": "imagenet",
    },
    "ISIC-2016": {
        "image_ext": ".jpg",
        "mask_ext": ".png",
        "normalization": "raw",
    },
    "Kvasir-SEG": {
        "image_ext": ".jpg",
        "mask_ext": ".png",
        "normalization": "raw",
    },
}


IMAGENET_MEAN = np.array(
    [123.675, 116.28, 103.53],
    dtype=np.float32,
)

IMAGENET_STD = np.array(
    [58.395, 57.12, 57.375],
    dtype=np.float32,
)


def read_split(split_file):

    split_file = Path(split_file)

    if not split_file.is_file():
        raise FileNotFoundError(
            f"Split file not found: {split_file}"
        )

    with split_file.open("r", encoding="utf-8-sig") as f:
        sample_ids = [
            line.strip()
            for line in f
            if line.strip()
        ]

    if not sample_ids:
        raise ValueError(
            f"Empty split file: {split_file}"
        )

    return sample_ids


def normalize_image(image, normalization):


    image = image.astype(np.float32)

    if normalization == "imagenet":
        image = (image - IMAGENET_MEAN) / IMAGENET_STD

    elif normalization == "raw":
        pass

    else:
        raise ValueError(
            f"Unsupported normalization: {normalization}"
        )

    return image


class SNADDataset(Dataset):
    def __init__(
        self,
        root,
        split_file,
        dataset_name,
        image_size=512,
        transform=None,
        labeled=True,
        return_id=False,
    ):
        super().__init__()

        if dataset_name not in DATASET_CONFIG:
            raise ValueError(
                f"Unsupported dataset: {dataset_name}"
            )

        self.root = Path(root)
        self.dataset_name = dataset_name
        self.config = DATASET_CONFIG[dataset_name]

        self.transform = transform
        self.labeled = labeled
        self.return_id = return_id

        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = tuple(image_size)

        self.image_dir = self.root / "images"
        self.mask_dir = self.root / "mask"

        self.sample_ids = read_split(split_file)

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        sample_id = Path(sample_id).stem

        image_path = self.image_dir / (
            sample_id + self.config["image_ext"]
        )

        image = cv2.imdecode(
            np.fromfile(
                str(image_path),
                dtype=np.uint8,
            ),
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise FileNotFoundError(
                f"Unable to read image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )


        if self.labeled:
            mask_path = self.mask_dir / (
                sample_id + self.config["mask_ext"]
            )

            mask = cv2.imdecode(
                np.fromfile(
                    str(mask_path),
                    dtype=np.uint8,
                ),
                cv2.IMREAD_GRAYSCALE,
            )

            if mask is None:
                raise FileNotFoundError(
                    f"Unable to read mask: {mask_path}"
                )

            if image.shape[:2] != mask.shape[:2]:
                raise ValueError(
                    f"Image-mask size mismatch: {sample_id}"
                )

        else:

            mask = np.zeros(
                image.shape[:2],
                dtype=np.uint8,
            )

        if self.transform is not None:
            augmented = self.transform(
                image=image,
                mask=mask,
            )

            image = augmented["image"]
            mask = augmented["mask"]

        height, width = self.image_size

        image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )


        image = normalize_image(
            image,
            self.config["normalization"],
        )
        if mask.max() <= 1:
            mask = (mask > 0).astype(np.float32)
        else:
            mask = (mask > 127).astype(np.float32)
        if self.labeled:
            background = 1.0 - mask
        else:
            background = np.zeros_like(mask)

        image = image.transpose(2, 0, 1)

        mask = np.expand_dims(mask, axis=0)
        background = np.expand_dims(background, axis=0)

        image = torch.from_numpy(
            np.ascontiguousarray(image)
        ).float()

        mask = torch.from_numpy(
            np.ascontiguousarray(mask)
        ).float()

        background = torch.from_numpy(
            np.ascontiguousarray(background)
        ).float()

        if self.return_id:
            return image, (mask, background), sample_id

        return image, (mask, background)


def build_datasets(
    data_root,
    dataset_name,
    labeled_file,
    unlabeled_file,
    val_file,
    image_size=512,
    train_transform=None,
):

    labeled_dataset = SNADDataset(
        root=data_root,
        split_file=labeled_file,
        dataset_name=dataset_name,
        image_size=image_size,
        transform=train_transform,
        labeled=True,
    )

    unlabeled_dataset = SNADDataset(
        root=data_root,
        split_file=unlabeled_file,
        dataset_name=dataset_name,
        image_size=image_size,
        transform=train_transform,
        labeled=False,
    )

    val_dataset = SNADDataset(
        root=data_root,
        split_file=val_file,
        dataset_name=dataset_name,
        image_size=image_size,
        transform=None,
        labeled=True,
    )

    return (
        labeled_dataset,
        unlabeled_dataset,
        val_dataset,
    )