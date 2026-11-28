"""Build reusable features, split metadata and dataset coverage summaries."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .geometry import features, pair_labels
from .lags import preprocess_sequence
from .sources import DATASETS, FACE_DATASETS, download_dataset, examples

KEYS = ("pose", "arc_pose", "lag", "clock_lag", "track", "confidence")


def prepare(name, raw, cache, frames=32, bins=24):
    root = Path(cache) / name
    root.mkdir(parents=True, exist_ok=True)
    seen = set()
    records = []
    buffers = {key: [] for key in KEYS}
    for example in examples(name, raw):
        if example.key in seen:
            raise ValueError(f"Duplicate sample key: {example.key}")
        seen.add(example.key)
        record = {"id": example.key, "label": example.label, "group": example.group,
                  "split": example.split}
        records.append(record)
        geometry = features(example.landmarks, include_face=name in FACE_DATASETS)
        arrays = preprocess_sequence(geometry, frames=frames, bins=bins)
        for key, array in zip(KEYS, arrays):
            buffers[key].append(array.astype(np.float16))
        if len(records) % 5000 == 0:
            print(f"{name}: {len(records):,} clips prepared", flush=True)

    labels = sorted({row["label"] for row in records})
    label_index = {label: index for index, label in enumerate(labels)}
    subsets = ("train", "val", "test")
    counts = Counter(record["split"] for record in records)
    training_labels = {item["label"] for item in records if item["split"] == "train"}
    if len(counts) != 3 or len(labels) < 2 or not records:
        raise ValueError(f"Incomplete dataset {name}.")
    if set(labels) != training_labels:
        raise ValueError(f"Labels with no training clips: {set(labels) - training_labels}")
    ids = {s: [i for i, item in enumerate(records) if item["split"] == s] for s in subsets}
    groups = {s: sorted({records[i]["group"] for i in ids[s]}) for s in subsets}
    overlap = {f"{a}/{b}": len(set(groups[a]) & set(groups[b]))
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(overlap.values()):
        raise ValueError(f"Signer leakage in {name} split: {overlap}.")
    for key, values in buffers.items():
        path = root / f"{key}.part.npy"
        np.save(path, np.stack(values), allow_pickle=False)
        path.replace(root / f"{key}.npy")
        values.clear()
    np.save(root / "labels.npy", np.asarray([label_index[item["label"]] for item in records]),
            allow_pickle=False)
    meta = {"dataset": name, "counts": counts, "labels": labels, "frames": frames, "bins": bins,
            "pairs": pair_labels(), "indices": ids, "groups": groups, "group_overlap": overlap,
            "records": records}
    temp = root / "metadata.part.json"
    temp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
    temp.replace(root / "metadata.json")
    print(f"{name}: {dict(counts)}, {len(labels)} labels, group overlaps {overlap}", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--bins", type=int, default=24)
    args = parser.parse_args()
    if args.frames < 4 or args.bins < 4:
        parser.error("At least four frames and bins are required.")
    for name in args.datasets:
        if args.download:
            download_dataset(name, args.raw)
        prepare(name, args.raw, args.cache, args.frames, args.bins)


if __name__ == "__main__":
    main()
