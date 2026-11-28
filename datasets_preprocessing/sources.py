"""Downloads and landmark adapters for the two sign recognition benchmarks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import shutil
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

from .geometry import FACE_IDS, MOUTH_IDS, POSE_IDS, Landmarks


DATASET_TITLES = {"lsa64": "LSA64", "libras_ufop": "LIBRAS-UFOP"}
DATASETS = tuple(DATASET_TITLES)
FACE_DATASETS = ("libras_ufop",)
LSA_ARCHIVE = "https://www.kaggle.com/api/v1/datasets/download/marcmarais/lsa64handskeletaldata"
UFOP_REVISION = "f845bf2caed05f2c0874cc72dd8f86bb3c6ff486"
UFOP_SHARDS = tuple(f"{index:04d}.parquet" for index in range(3))
UFOP_BASE = f"https://huggingface.co/datasets/danielelvs/ufop_mediapipe/resolve/{UFOP_REVISION}/default/train"
UFOP_SPLIT = {"p01": "train", "p02": "train", "p03": "train", "p04": "val", "p05": "test"}


@dataclass(frozen=True)
class Example:
    key: str
    label: str
    group: str
    split: str
    landmarks: Landmarks


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        return
    partial = path.with_suffix(path.suffix + ".partial")
    error = None
    for _ in range(3):
        try:
            request = Request(url, headers={"User-Agent": "SignedLagKAN research dataset loader"})
            with urlopen(request, timeout=150) as remote, partial.open("wb") as local:
                shutil.copyfileobj(remote, local, length=1024 * 1024)
            partial.replace(path)
            return
        except (URLError, TimeoutError, OSError) as exc:
            error = exc
    raise RuntimeError(f"Download failed for {url}") from error


def download_dataset(name, raw):
    raw = Path(raw)
    if name == "lsa64":
        fetch(LSA_ARCHIVE, raw / "lsa64-kaggle.zip")
    elif name == "libras_ufop":
        with ThreadPoolExecutor(max_workers=len(UFOP_SHARDS)) as pool:
            list(pool.map(lambda file: fetch(f"{UFOP_BASE}/{file}", raw / name / file), UFOP_SHARDS))
    else:
        raise ValueError(f"Unknown dataset: {name}")


def lsa_examples(raw):
    import pandas as pd

    coords = [f"{side}_{i}_{d}" for side in ("right", "left") for i in range(21) for d in "xyz"]
    with ZipFile(raw / "lsa64-kaggle.zip") as archive:
        with archive.open("final_dataset_LSA64.csv") as source:
            data = pd.read_csv(source, usecols=["image", *coords, "target"],
                               keep_default_na=False,
                               dtype={identifier: "float32" for identifier in coords})
    index = data["image"].str.extract(r"^(\d{3}_\d{3}_\d{3})_(\d+)")
    if index.isna().any().any():
        raise ValueError("Unexpected clip/frame identifier in LSA64.")
    data["clip"] = index[0]
    data["frame"] = index[1].astype(int)
    data.sort_values(["clip", "frame"], inplace=True, kind="stable")
    for key, table in data.groupby("clip", sort=False):
        label_id, signer, _ = key.split("_")
        group = int(signer)
        split = "train" if group <= 7 else "val" if group == 8 else "test"
        points = table[coords].to_numpy(dtype=np.float32).reshape(-1, 42, 3)
        yield Example(key, label_id, signer, split, Landmarks(
            points[:, 21:], points[:, :21]
        ))


def coordinate_columns(kind, indices):
    return [f"{kind}_{index}_{axis}" for index in indices for axis in "xyz"]


def ufop_examples(raw):
    import pandas as pd

    root = raw / "libras_ufop"
    identifiers = ["sample_id", "sequence_id", "participant_id", "sign_id", "frame_id"]
    left = coordinate_columns("hand_0", range(21))
    right = coordinate_columns("hand_1", range(21))
    pose = coordinate_columns("pose", POSE_IDS)
    face = coordinate_columns("face", FACE_IDS)
    columns = [*identifiers, *left, *right, *pose, *face]
    data = pd.concat([pd.read_parquet(root / file, columns=columns) for file in UFOP_SHARDS],
                     ignore_index=True)
    if data[identifiers].isna().any().any() or data.duplicated(["sample_id", "frame_id"]).any():
        raise ValueError("LIBRAS-UFOP contains missing identifiers or duplicate sample frames.")
    if set(data["participant_id"]) != set(UFOP_SPLIT):
        raise ValueError("The LIBRAS-UFOP snapshot does not contain the expected five participants.")
    if (data.groupby("sequence_id")["participant_id"].nunique() > 1).any():
        raise ValueError("A LIBRAS-UFOP source sequence crosses participant groups.")
    data.sort_values(["sample_id", "frame_id"], inplace=True, kind="stable")

    def points(table, names):
        return table[names].to_numpy(dtype=np.float32).reshape(len(table), -1, 3)

    for key, table in data.groupby("sample_id", sort=False):
        if (table[["sequence_id", "participant_id", "sign_id"]].nunique() != 1).any():
            raise ValueError(f"Inconsistent LIBRAS-UFOP annotations for {key}.")
        group = str(table["participant_id"].iloc[0])
        label = f"{int(table['sign_id'].iloc[0]):03d}"
        face_points = points(table, face)
        # The hand roots in blocks 0 and 1 align with pose wrists 15 and 16, respectively.
        yield Example(key, label, group, UFOP_SPLIT[group], Landmarks(
            points(table, left), points(table, right), points(table, pose),
            face_points[:, -len(MOUTH_IDS):], face_points,
        ))


def examples(name, raw):
    loaders = {"lsa64": lsa_examples, "libras_ufop": ufop_examples}
    return loaders[name](Path(raw))
