"""Re-evaluate all deployed weights on the prepared test sets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8

from .data import FeatureData
from .metrics import accuracy_at_k
from .training import predict, write_json


def verify(cache, results, threads):
    torch.set_num_threads(threads)
    records = []
    for dataset in DATASETS:
        folder = results / "deployment" / dataset
        model = load_int8(folder / "model.int8.npz")
        recorded = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        model_config = recorded["training"]
        data = FeatureData(cache, dataset)
        logits, labels = predict(
            model, data, "test", "cpu", 192, model_config["clock"], model_config["arc_pose"]
        )
        top1 = float((logits.argmax(1) == labels).mean())
        top5 = accuracy_at_k(logits, labels, 5)
        size = (folder / "model.int8.npz").stat().st_size
        expected = recorded["test"]
        matches = bool(np.isclose(top1, expected["top1"]) and np.isclose(top5, expected["top5"])
                       and size == recorded["checkpoint_bytes"] and len(labels) == expected["n"])
        document = {"dataset": dataset, "test_clips": len(labels), "top1": top1,
                    "top5": top5, "serialized_bytes": size, "matches_logged_test": matches}
        records.append(document)
        print(f"{dataset}: {len(labels)} test clips · {top1:.4f} top-1 · verified={matches}")
    write_json(results / "verification.json", records)
    if not all(record["matches_logged_test"] for record in records):
        raise SystemExit("An evaluation differs from its recorded metrics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    verify(args.cache, args.results, args.threads)


if __name__ == "__main__":
    main()
