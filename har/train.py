"""Train one HAR model and select its checkpoint using validation macro-F1."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ACTIVITIES, CHANNELS, SPLIT_SEED, labelled_indices, prepare
from .models import ActivityCNN, augment, fixmatch_loss


@torch.inference_mode()
def validate(model, x, y):
    model.eval()
    prediction = torch.cat([model(batch).argmax(dim=1) for batch in x.split(256)])
    classes = len(ACTIVITIES)
    confusion = torch.bincount(y * classes + prediction, minlength=classes ** 2)
    confusion = confusion.reshape(classes, classes).float()
    correct = confusion.diag()
    support = confusion.sum(dim=0) + confusion.sum(dim=1)
    return {
        "validation_accuracy": (correct.sum() / len(y)).item(),
        "validation_macro_f1": (2 * correct / support.clamp_min(1)).mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("supervised", "fixmatch"), required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--unlabelled-multiplier", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--lambda-u", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if not 0 < args.fraction <= 1 or not 0 <= args.threshold <= 1:
        parser.error("Fraction must be in (0, 1] and threshold in [0, 1]")
    if min(args.epochs, args.steps_per_epoch, args.batch_size,
           args.unlabelled_multiplier, args.threads) < 1 or args.seed < 0:
        parser.error("Training sizes must be positive and seed must be nonnegative")
    if not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.lambda_u) or args.lambda_u < 0:
        parser.error("Learning rate must be positive and lambda-u must be nonnegative")
    if args.method == "fixmatch" and args.fraction == 1:
        parser.error("FixMatch requires an unlabelled pool")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    labelled_rng = torch.Generator().manual_seed(args.seed)
    unlabelled_rng = torch.Generator().manual_seed(args.seed + 1)

    splits, mean, std = prepare(args.data)
    train, val = splits["train"], splits["validation"]
    selected, withheld = labelled_indices(train.y, args.fraction, args.seed)
    if args.method == "fixmatch" and not len(withheld):
        parser.error("Rounded labelled counts leave no unlabelled windows")
    x_l, y_l = torch.from_numpy(train.x[selected]), torch.from_numpy(train.y[selected])
    x_v, y_v = torch.from_numpy(val.x), torch.from_numpy(val.y)
    # The FixMatch branch receives only signals from the withheld windows.
    x_u = torch.from_numpy(train.x[withheld]) if args.method == "fixmatch" else None

    model = ActivityCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    history = []
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        supervised_total = unsupervised_total = 0.0
        accepted_total = 0
        for batch_index in range(args.steps_per_epoch):
            indices = torch.randint(len(x_l), (args.batch_size,), generator=labelled_rng)
            # Independent per-step RNG keeps the labelled view matched across methods.
            step = (epoch - 1) * args.steps_per_epoch + batch_index
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(args.seed + step)
                supervised = F.cross_entropy(model(augment(x_l[indices])), y_l[indices])
            loss = supervised
            if x_u is not None:
                size = args.batch_size * args.unlabelled_multiplier
                indices = torch.randint(len(x_u), (size,), generator=unlabelled_rng)
                unsupervised, accepted = fixmatch_loss(model, x_u[indices], args.threshold)
                loss = loss + args.lambda_u * unsupervised
                unsupervised_total += unsupervised.item()
                accepted_total += accepted
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            supervised_total += supervised.item()

        row = {
            "epoch": epoch,
            "supervised_loss": supervised_total / args.steps_per_epoch,
            **validate(model, x_v, y_v),
        }
        if x_u is not None:
            row["unlabelled_loss"] = unsupervised_total / args.steps_per_epoch
            row["pseudo_label_acceptance"] = accepted_total / (args.steps_per_epoch * size)
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["validation_macro_f1"] > best:
            best = row["validation_macro_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), args.out / "model.pt")

    with args.data.open("rb") as handle:
        dataset_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    np.savez(args.out / "protocol.npz", labelled_indices=selected, withheld_indices=withheld,
             validation_subjects=np.unique(val.subjects), channel_mean=mean, channel_std=std)
    result = {
        "config": {**vars(args), "data": str(args.data), "out": str(args.out)},
        "dataset_sha256": dataset_sha256,
        "split_seed": SPLIT_SEED, "activities": ACTIVITIES, "channels": CHANNELS,
        "labelled_windows": len(selected), "withheld_windows": len(withheld),
        "best_epoch": best_epoch, "history": history,
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
