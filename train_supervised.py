import torch

from models import (
    build_model,
)

from utils import loss as L

from utils.utils import (
    setup,
    loader,
    fit,
    step,
)


def train_step(
    model,
    optimizer,
    x,
    y,
    c,
):

    # Forward propagation
    output = model(x)

    fs, fn = output[-2:]
    loss_sup = L.supervised(
        output,
        y,
        c,
    )

    mixed_logits, _ = model.recombine(
        fs,
        fn,
    )

    loss_rec = L.seg(
        mixed_logits,
        y,
    )

    # Stage I objective
    loss = (
        loss_sup
        + c["mix"] * loss_rec
    )

    step(optimizer, loss)

    return loss.item()

def main():

    c = setup("supervised")

    data = loader(c, "train")

    model = build_model(
        backbone=c["backbone"],
        pretrained=c["pretrained"],
    ).to(c["device"])


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=c["lr"],
        weight_decay=c["weight_decay"],
    )



    def train_epoch(epoch):


        total_loss = 0.0

        for x, (y, _) in data:

            x = x.to(c["device"])

            y = y.to(c["device"])

            total_loss += train_step(
                model,
                optimizer,
                x,
                y,
                c,
            )

        return total_loss / len(data)

    fit(
        model,
        optimizer,
        train_epoch,
        c,
    )


if __name__ == "__main__":

    main()