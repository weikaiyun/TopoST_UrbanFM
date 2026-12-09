"""Download and safely extract only the OpenCity files used by the main table."""
import argparse
from pathlib import Path
import stat
import zipfile

FILES = [f"{name}.zip" for name in (
    "CHI_TAXI", "METR_LA", "NYC_BIKE-3", "NYC_TAXI", "PEMS04", "PEMS07M", "PEMS08",
    "PEMS_BAY", "TrafficCD", "TrafficHZ", "TrafficJN", "TrafficSH", "TrafficZZ",
    "ca_his_raw_2020.h5", "ca_meta",
)]


def extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"unsafe ZIP member: {member.filename}")
        z.extractall(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("datasets/opencity_raw"))
    p.add_argument("--revision", default="6fbaa4d0bb99bfef7ee635326d4d09332d8f4d7b", help="Hugging Face dataset revision")
    args = p.parse_args()
    from huggingface_hub import hf_hub_download
    args.output.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        archive = hf_hub_download(repo_id="hkuds/OpenCity-dataset", repo_type="dataset",
                                  filename=name, revision=args.revision, local_dir=args.output)
        print(f"Extracting {name}", flush=True)
        extract(archive, args.output)


if __name__ == "__main__":
    main()
