import inspect

import albumentations as A
import cv2


def build_coarse_dropout(
    probability,
    max_holes=10,
    max_height=32,
    max_width=32,
):


    parameters = inspect.signature(
        A.CoarseDropout
    ).parameters

    if "num_holes_range" in parameters:
        return A.CoarseDropout(
            num_holes_range=(max_holes, max_holes),
            hole_height_range=(max_height, max_height),
            hole_width_range=(max_width, max_width),
            p=probability,
        )
    return A.CoarseDropout(
        max_holes=max_holes,
        max_height=max_height,
        max_width=max_width,
        fill_value=0,
        mask_fill_value=None,
        p=probability,
    )


def build_train_transform(
    probability=0.5,
    rotation_limit=35,
    max_holes=10,
    max_height=32,
    max_width=32,
):
    transform = A.Compose([
        A.Rotate(
            limit=rotation_limit,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=probability,
        ),

        A.HorizontalFlip(
            p=probability,
        ),

        A.VerticalFlip(
            p=probability,
        ),

        build_coarse_dropout(
            probability=probability,
            max_holes=max_holes,
            max_height=max_height,
            max_width=max_width,
        ),
    ])

    return transform


def get_supervised_transform():

    return build_train_transform(
        probability=0.3,
        rotation_limit=35,
        max_holes=10,
        max_height=32,
        max_width=32,
    )


def get_semi_supervised_transform():
    return build_train_transform(
        probability=0.5,
        rotation_limit=35,
        max_holes=10,
        max_height=32,
        max_width=32,
    )


def get_validation_transform():
    return None


def get_transform(stage="semi_supervised"):
    if stage == "supervised":
        return get_supervised_transform()

    elif stage == "semi_supervised":
        return get_semi_supervised_transform()

    elif stage in ("validation", "test"):
        return get_validation_transform()

    else:
        raise ValueError(
            f"Unsupported training stage: {stage}"
        )