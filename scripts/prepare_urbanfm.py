"""Validate and link the released Baidu METIS pools without copying time series."""
import argparse
import json
from pathlib import Path

import pandas as pd

from urbanfm.data.patches import load_spatial_partitions

ROOT = Path(__file__).resolve().parents[1]


def link(source, destination):
    source = source.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        if destination.resolve() != source:
            raise ValueError(f"refusing to replace {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=source.is_dir())


def prepare(source, output, pools=None):
    expected = json.loads((ROOT / "assets/urbanfm_datasets.json").read_text())
    if not (source / "metis_eval_datasets").is_dir() and (source / "datasets/metis_eval_datasets").is_dir():
        source = source / "datasets"
    pools = pools or list(expected)
    for pool in pools:
        for name in expected[pool]:
            directory = source / pool / name
            for file in [f"{name}_temporal.pkl", f"{name}_spatial.pkl", f"{name}_adjacency.npz",
                         "index_16.pkl", "mask_16.pkl", "core_index_16.pkl", "partition_16.json"]:
                if not (directory / file).is_file():
                    raise FileNotFoundError(f"missing {directory / file}; obtain the prepared METIS pool from the shared datasets folder")
            spatial = pd.read_pickle(directory / f"{name}_spatial.pkl")
            load_spatial_partitions(source / pool, name, 16, len(spatial), metis_context_mode="core")
            link(directory, output / pool / name)
        print(f"Validated {pool}: {len(expected[pool])} datasets", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "urbanfm_source.json").write_text(json.dumps({"source": str(source.resolve()), "pools": pools}, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="downloaded datasets folder")
    p.add_argument("--output", type=Path, default=ROOT / "datasets")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    prepare(args.source, args.output, ["metis_eval_datasets"] if args.eval_only else None)


if __name__ == "__main__":
    main()
