from pathlib import Path

import cv2
import numpy as np
import torch

from models import load_model
from utils.utils import setup, loader


def dice_score(gt, pred):


    gt = np.asarray(gt, dtype=bool)
    pred = np.asarray(pred, dtype=bool)

    intersection = np.logical_and(gt, pred).sum()

    denominator = gt.sum() + pred.sum()

    if denominator == 0:
        return 1.0

    return float(2.0 * intersection / denominator)


@torch.no_grad()
def main():

    c = setup("evaluate")

    model = load_model(
        c["checkpoint"]
    ).to(c["device"])

    model.eval()

    data_loader = loader(c, "val")

    mask_dir = Path(c["out"]) / "masks"

    mask_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dice_scores = []

    for x, (y, _), names in data_loader:

        x = x.to(c["device"])

        logits = model(x)[0]

        probability = torch.sigmoid(logits)

        prediction = (
            probability > c["threshold"]
        ).cpu().numpy()

        for name, gt, pred in zip(
            names,
            y.numpy(),
            prediction,
        ):

            gt_mask = gt[0] > 0.5

            pred_mask = pred[0]

            dice_scores.append(
                dice_score(gt_mask, pred_mask)
            )

            filename = Path(name).stem + ".png"

            save_path = mask_dir / filename

            if not cv2.imwrite(
                str(save_path),
                pred_mask.astype(np.uint8) * 255,
            ):
                raise OSError(f"Failed to save {save_path}")

    if not dice_scores:
        raise ValueError("Empty evaluation dataset.")

    mean_dice = np.mean(dice_scores)

    print(f"Mean Dice: {mean_dice * 100:.2f}%")


if __name__ == "__main__":
    main()