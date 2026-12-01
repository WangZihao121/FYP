"""Load, audit and standardize the official UCI HAR inertial windows."""
import argparse
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ACTIVITIES = (
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
)
CHANNELS = tuple(
    f"{sensor}_{axis}"
    for sensor in ("body_acc", "body_gyro", "total_acc")
    for axis in "xyz"
)
WINDOW = 128
SPLIT_SEED = 42


@dataclass
class Partition:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray

    def __getitem__(self, index):
        return Partition(self.x[index], self.y[index], self.subjects[index])


def _read(archive, split):
    suffix = f"{split}/subject_{split}.txt"
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive path ending in {suffix}")
    prefix = matches[0][:-len(suffix)]

    def load(path, dtype):
        with archive.open(f"{prefix}{split}/{path}") as handle:
            return np.loadtxt(handle, dtype=dtype)

    x = np.stack([
        load(f"Inertial Signals/{channel}_{split}.txt", np.float32)
        for channel in CHANNELS
    ], axis=1)
    y = load(f"y_{split}.txt", np.int64) - 1
    subjects = load(f"subject_{split}.txt", np.int64)
    n, people = {"train": (7352, 21), "test": (2947, 9)}[split]
    if (
        x.shape != (n, len(CHANNELS), WINDOW)
        or y.shape != (n,) or subjects.shape != (n,)
        or np.unique(subjects).size != people
        or np.any((subjects < 1) | (subjects > 30))
        or set(y) != set(range(len(ACTIVITIES)))
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Unexpected UCI HAR shape, labels, subjects or values in {split}")
    return Partition(x, y, subjects)


def load_official(path):
    """Read either UCI's current wrapper ZIP or the original inner ZIP."""
    with zipfile.ZipFile(path) as archive:
        inner = [name for name in archive.namelist() if name.endswith("UCI HAR Dataset.zip")]
        if inner:
            if len(inner) != 1:
                raise ValueError("Unexpected duplicate inner archives")
            with zipfile.ZipFile(io.BytesIO(archive.read(inner[0]))) as nested:
                return _read(nested, "train"), _read(nested, "test")
        return _read(archive, "train"), _read(archive, "test")


def prepare(path):
    official_train, test = load_official(path)
    ids = np.unique(official_train.subjects)
    val_ids = np.random.default_rng(SPLIT_SEED).choice(ids, size=4, replace=False)
    is_val = np.isin(official_train.subjects, val_ids)
    train, val = official_train[~is_val], official_train[is_val]
    splits = {"train": train, "validation": val, "test": test}
    subject_sets = [set(part.subjects) for part in splits.values()]
    if sum(map(len, subject_sets)) != len(set.union(*subject_sets)):
        raise ValueError("Participant overlap between partitions")
    for name, part in splits.items():
        if set(part.y) != set(range(len(ACTIVITIES))):
            raise ValueError(f"Partition {name} does not contain every activity")
    mean = train.x.mean(axis=(0, 2), dtype=np.float64, keepdims=True).astype(np.float32)
    std = train.x.std(axis=(0, 2), dtype=np.float64, keepdims=True).astype(np.float32)
    if (std <= 0).any():
        raise ValueError("Found a constant training channel")
    for part in splits.values():
        part.x = (part.x - mean) / std
    return splits, mean, std


def labelled_indices(y, fraction, seed):
    """Stratify within the train pool and round each class count independently."""
    if not 0 < fraction <= 1:
        raise ValueError("Labelled fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    labelled = []
    for activity in range(len(ACTIVITIES)):
        indices = rng.permutation(np.flatnonzero(y == activity))
        count = min(len(indices), max(1, round(fraction * len(indices))))
        labelled.extend(indices[:count])
    labelled = np.sort(labelled)
    return labelled, np.setdiff1d(np.arange(len(y)), labelled, assume_unique=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    splits, mean, std = prepare(args.data)
    print(json.dumps({
        "channel_order": CHANNELS,
        "window_samples": WINDOW,
        "sampling_hz": 50,
        "official_overlap": 0.5,
        "split_seed": SPLIT_SEED,
        "splits": {
            name: {
                "shape_NCT": part.x.shape,
                "subjects": sorted(np.unique(part.subjects).tolist()),
                "activity_counts": dict(zip(
                    ACTIVITIES, np.bincount(part.y, minlength=len(ACTIVITIES)).tolist()
                )),
            }
            for name, part in splits.items()
        },
        "train_channel_mean_before": mean.ravel().tolist(),
        "train_channel_std_before": std.ravel().tolist(),
        "train_channel_mean_after": splits["train"].x.mean(axis=(0, 2)).tolist(),
        "train_channel_std_after": splits["train"].x.std(axis=(0, 2)).tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
