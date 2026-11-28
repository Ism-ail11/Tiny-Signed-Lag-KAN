"""Score externally validated gloss pairs from saved predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def evaluate(path, metadata, pairs):
    classes = json.loads(Path(metadata).read_text())["labels"]
    index = {name: i for i, name in enumerate(classes)}
    with np.load(path, allow_pickle=False) as archive:
        logits = archive["logits"]
        truth = archive["labels"]
    labels = set(truth.tolist())
    with Path(pairs).open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            first, second = index.get(row["gloss_a"]), index.get(row["gloss_b"])
            status = {"gloss_a": row["gloss_a"], "gloss_b": row["gloss_b"], "source": row.get("source", "")}
            if first is None or second is None or first == second or not {first, second} <= labels:
                yield {**status, "n": 0, "accuracy": None}
                continue
            select = (truth == first) | (truth == second)
            margin = logits[select, first] - logits[select, second]
            margin = np.where(truth[select] == first, margin, -margin)
            yield {**status, "n": int(select.sum()),
                   "accuracy": float(np.mean(margin > 0) + 0.5 * np.mean(margin == 0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(evaluate(args.predictions, args.metadata, args.pairs)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
