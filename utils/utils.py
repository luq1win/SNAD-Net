import argparse
import csv
import json
import random

from pathlib import Path

import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader

from datasets.dataset import (
    SNADDataset,
    read_split,
)

from datasets.transforms import get_transform

from .loss import seg


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


def setup(stage):

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config.yaml",
    )

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument("--root")

    parser.add_argument(
        "--split",
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--fold",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--run",
        default="r1",
    )

    parser.add_argument("--device")

    parser.add_argument(
        "--checkpoint",
        required=stage != "supervised",
    )

    args = parser.parse_args()

    cfg = yaml.safe_load(
        Path(args.config).read_text(
            encoding="utf-8"
        )
    )

    dataset = args.dataset
    if args.split is None:

        args.split = (
            "20%"
            if dataset in (
                "ISIC-2016",
                "Kvasir-SEG",
            )
            else "1_2"
        )
    

    c = {
        **cfg,
        **cfg["datasets"][dataset],
        **cfg.get(stage, {}),
    }
    if args.seed is not None:
            c["seed"] = args.seed

    c.update(
        dataset=dataset,
        stage=stage,
        fold=args.fold,
        split=args.split,
        checkpoint=args.checkpoint,
        device=args.device or c["device"],
    )

    c["root"] = str(
        Path(args.root or c["data_root"])
        / dataset
    )

    base = Path(c["split_root"]) / dataset



    folder = base / args.split

    suffix = f"{args.fold}_{args.split}.txt"

    files = {
        "train": folder / ("train_" + suffix),

        "unlabeled": folder / ("unlabeled_" + suffix),

        "val": folder / f"val_{args.fold}.txt",
    }

    c["files"] = {
        key: str(value)
        for key, value in files.items()
    }

    # Verify data partitions
    groups = [
        [
            Path(name).stem
            for name in read_split(file)
        ]
        for file in files.values()
    ]

    ids = sum(groups, [])

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate IDs or overlapping splits."
        )

    labeled, unlabeled, evaluation = map(
        len,
        groups,
    )

    ratio = labeled / (labeled + unlabeled)

    print(
        f"Dataset: {dataset}\n"
        f"Labeled: {labeled}\n"
        f"Unlabeled: {unlabeled}\n"
        f"Evaluation: {evaluation}\n"
        f"Labeled ratio: {ratio:.2%}"
    )

    if c["role"] not in ("validation", "test"):
        raise ValueError(
            "Invalid evaluation role."
        )

    run = (
        Path(c["output"])
        / dataset
        / args.split
        / f"fold{args.fold}"
        / args.run
        / stage
    )

    c["out"] = str(run)

    set_seed(c["seed"])

    run.mkdir(
        parents=True,
        exist_ok=False,
    )

    (run / "config.json").write_text(
        json.dumps(c, indent=2),
        encoding="utf-8",
    )

    return c


def loader(c, key):


    training = key != "val"

    stage = (
        "supervised"
        if c["stage"] == "supervised"
        else "semi_supervised"
    )

    transform = (
        get_transform(stage)
        if training else None
    )

    dataset = SNADDataset(
        root=c["root"],
        split_file=c["files"][key],
        dataset_name=c["dataset"],
        image_size=c["size"],
        transform=transform,
        labeled=key != "unlabeled",
        return_id=not training,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=c["batch"],
        shuffle=training,
        drop_last=training,
        num_workers=c["workers"],
    )

    if not len(data_loader):
        raise ValueError(
            "Insufficient samples for batch size."
        )

    return data_loader


def step(optimizer, loss):

    if not torch.isfinite(loss):
        raise FloatingPointError(loss.item())

    optimizer.zero_grad(
        set_to_none=True
    )

    loss.backward()

    optimizer.step()


@torch.no_grad()
def validate(model, data_loader, c):


    model.eval()

    dice_scores = []
    iou_scores = []
    losses = []

    for x, (y, _), _ids in data_loader:

        x = x.to(c["device"])

        logits = model(x)[0]

        loss = seg(
            logits,
            y.to(c["device"]),
        )

        losses.append(loss.item())

        prediction = (
            logits.sigmoid() > c["threshold"]
        ).cpu().numpy()

        for gt, pred in zip(
            y.numpy(),
            prediction,
        ):
            gt_mask = gt[0] > 0.5
            pred_mask = pred[0]

            intersection = np.logical_and(gt_mask, pred_mask).sum()
            union = np.logical_or(gt_mask, pred_mask).sum()
            denominator = gt_mask.sum() + pred_mask.sum()
            dice = (
                 2.0 * intersection / denominator
                 if denominator > 0 else 1.0
                )
            iou = intersection / union if union > 0 else 1.0
            dice_scores.append(dice)
            iou_scores.append(iou)

           

    return (
    float(np.mean(losses)),
    float(np.mean(dice_scores)),
    float(np.mean(iou_scores)),
)


def fit(model, optimizer, epoch_fn, c):

    output = Path(c["out"])

    val_loader = (
        loader(c, "val")
        if c["role"] == "validation"
        else None
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=c["patience"],
    )

    best_score = -1.0

    log_file = output / "log.csv"

    with log_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "lr",
            "loss",
            "val_loss",
            "val_iou",
        ])

        for epoch in range(c["epochs"]):

            model.train()

            model.dwt.eval()

            lr = optimizer.param_groups[0]["lr"]

            train_loss = epoch_fn(epoch)

            val_loss = ""
            val_iou = ""

            if val_loader is not None:

                val_loss, val_dice, val_iou = validate(
                    model,
                    val_loader,
                    c,
                )

                score=val_dice+val_iou

                if score> best_score:

                    best_score = score

                    torch.save(
                        model.state_dict(),
                        output / "best.pth",
                    )

            completed = epoch + 1

            if (
                completed in c.get("milestones", [])
                and completed < c["epochs"]
            ):

                torch.save(
                    model.state_dict(),
                    output / f"epoch_{completed:03d}.pth",
                )

            writer.writerow([
                completed,
                lr,
                train_loss,
                val_loss,
                val_iou,
            ])

            f.flush()

            print(
                f"Epoch {completed}/{c['epochs']} | "
                f"Loss {train_loss:.5f} | "
                f"Val IoU {val_iou}"
            )

    torch.save(
        model.state_dict(),
        output / "last.pth",
    )