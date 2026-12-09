"""Prepare native-day pools from the Hugging Face files and bundled partitions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from urbanfm.data.opencity_protocol import source_spec, split_bounds, SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locate(root, name):
    direct = root / name
    if direct.is_file():
        return direct
    found = [p for p in root.rglob(name) if p.is_file() and "__MACOSX" not in p.parts]
    if len(found) != 1:
        raise ValueError(f"expected one {name} under {root}, found {len(found)}")
    return found[0]


def calendar(count, spec):
    slot = np.arange(count) + spec.day_start_minutes // spec.interval_minutes
    weekday = (spec.week_start - 1 + slot // spec.day_steps) % (5 if spec.weekday_only else 7)
    return np.column_stack((slot % spec.day_steps / spec.day_steps, weekday / 7)).astype("float32")


def prepare(raw_root, output, selected=None):
    records = json.loads((ROOT / "assets/opencity_partitions.json").read_text())["datasets"]
    names = list(records) if selected is None else selected
    if set(names) - records.keys():
        raise ValueError("unknown OpenCity dataset")
    hdf = None
    for name in names:
        record = records[name]
        pool, meta = record["pool"], dict(record["metadata"])
        destination = output / f"opencity_{pool}_datasets" / name
        if destination.exists():
            existing = json.loads((destination / "metadata.json").read_text())
            if existing.get("partition_asset_sha256") != sha(ROOT / "assets/opencity_partitions.json"):
                raise ValueError(f"{destination}: partition asset changed; use a new output directory")
            for filename, digest in existing["output_sha256"].items():
                if sha(destination / filename) != digest:
                    raise ValueError(f"{destination / filename}: existing output changed")
            print(f"Verified {name}", flush=True)
            continue
        spec = source_spec(name, pool)
        candidates = list(raw_root.rglob(f"{name}.npz"))
        if name.startswith("CAD") and not candidates:
            if hdf is None:
                hdf = pd.read_hdf(locate(raw_root, "ca_his_raw_2020.h5"), start=0, stop=121 * 288)
                hdf.columns = hdf.columns.astype(str)
            values = hdf.loc[:, record["node_ids"]].to_numpy()[spec.start:spec.stop]
        else:
            path = locate(raw_root, f"{name}.npz")
            with np.load(path, allow_pickle=False) as archive:
                values = archive["data"]
            if values.ndim == 3:
                values = values[..., 0]
            if spec.node_first:
                values = values.T
            values = values[spec.start:spec.stop]
        values = np.ascontiguousarray(values)
        if list(values.shape) != meta["selected_shape"] or str(values.dtype) != meta["dtype"]:
            raise ValueError(f"{name}: data shape/dtype differs from the paper release")
        if hashlib.sha256(values[:512].tobytes()).hexdigest() != record["first512_sha256"]:
            raise ValueError(f"{name}: data values/node order differ from the paper release")
        indices = np.asarray(record["indices"], dtype=np.int64)
        score_nodes = np.asarray(record["score_nodes"], dtype=bool)
        if not np.array_equal(np.sort(indices[score_nodes]), np.arange(values.shape[1])):
            raise ValueError(f"{name}: invalid node ownership")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=destination.parent) as temp:
            staged = Path(temp) / name
            staged.mkdir()
            for filename, array in {"values.npy": values, "observed.npy": np.isfinite(values),
                                    "calendar.npy": calendar(len(values), spec), "indices.npy": indices,
                                    "score_nodes.npy": score_nodes}.items():
                np.save(staged / filename, array, allow_pickle=False)
            if sha(staged / "values.npy") != record["values_sha256"]:
                raise ValueError(f"{name}: full selected data differs from the verified release")
            (staged / "node_ids.json").write_text(json.dumps(record["node_ids"]) + "\n")
            windows = {}
            for split in ("train", "validation", "test"):
                begin, end = split_bounds(len(values), meta["split_ratios"], split)
                windows[split] = max(0, end - begin - 2 * spec.day_steps + 1)
            meta.update(dataset=name, schema_version=SCHEMA_VERSION, pool=pool, spatial_window=16,
                        window_stride=1, window_counts=windows, source_root=str(raw_root.resolve()),
                        interpolation=False, resampling=False, clipping=False,
                        partition_asset_sha256=sha(ROOT / "assets/opencity_partitions.json"))
            meta["output_sha256"] = {f.name: sha(f) for f in staged.iterdir()}
            (staged / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            os.replace(staged, destination)
        print(f"Prepared {name}: {values.shape}", flush=True)
    for pool in ("pretrain", "eval"):
        root = output / f"opencity_{pool}_datasets"
        if root.exists():
            ready = [n for n in records if records[n]["pool"] == pool and (root / n / "metadata.json").is_file()]
            manifest = {"schema_version": SCHEMA_VERSION, "protocol": "urbanfm_opencity_native_day",
                        "pool": pool, "datasets": ready, "spatial_window": 16}
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=ROOT / "datasets/opencity_raw")
    p.add_argument("--output", type=Path, default=ROOT / "datasets")
    p.add_argument("--datasets", help="optional subset for preparation/verification")
    args = p.parse_args()
    prepare(args.raw_root, args.output, args.datasets.split(",") if args.datasets else None)


if __name__ == "__main__":
    main()
