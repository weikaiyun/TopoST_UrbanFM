"""Optional: compare a real batch and saved weights against the source implementation."""
import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def worker(args):
    sys.path.insert(0, str(args.implementation))
    import torch
    from urbanfm.engine.foundation import FoundationPretrainEngine
    from urbanfm.engine.opencity import OpenCityPretrainEngine
    from urbanfm.runtime import seed_everything
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    config.update(device=torch.device("cpu"), use_multi_gpu=False, distributed=False,
                  device_ids=[], logger=logging.getLogger("parity"), saving_path=str(args.output.parent))
    seed_everything(config["seed"])
    native = config["experiment"] == "UrbanFM_OpenCity"
    engine = (OpenCityPretrainEngine if native else FoundationPretrainEngine)(SimpleNamespace(**config))
    engine.load_checkpoint(args.checkpoint)
    engine.model.eval()
    batch = torch.load(args.batch, weights_only=True)
    with torch.no_grad():
        if native:
            prediction, truth, valid = engine._predict(batch)
        else:
            x, spatial, topology = engine._unpack_forecasting_batch(batch)
            valid = batch["valid_mask"]
            normalized, _, means, stds = engine.normalize_and_mask(x, strategy="right_half", valid_mask=valid)
            prediction = engine.instance_denormalize_flow(engine._forward_model(normalized, topology, valid), means, stds)
            horizon = x.shape[-1] // 2
            core = spatial[..., 0].bool() & valid[:, None, :]
            prediction, truth = prediction[..., -horizon:][core], x[:, :1, :, -horizon:][core]
    torch.save(dict(prediction=prediction, truth=truth, valid=valid), args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--dataset")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--implementation", type=Path)
    p.add_argument("--batch", type=Path)
    args = p.parse_args()
    if args.worker:
        worker(args)
        return
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch
    from torch.utils.data import DataLoader
    from urbanfm.data.opencity import OpenCityDataset
    from urbanfm.data.foundation import LazyFoundationForecastDataset
    from urbanfm.data.loaders import _topology_options
    config = json.loads(args.config.read_text())
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        if config["experiment"] == "UrbanFM_OpenCity":
            dataset = OpenCityDataset(args.data_root, [args.dataset], split="test")
        else:
            dataset = LazyFoundationForecastDataset(args.data_root, args.dataset, 16,
                config["pretrain_temporal_window"], 1, config["train_val_test_ratio"],
                cache_path=temp / "cache", **_topology_options(SimpleNamespace(**config)))
        loader = DataLoader(dataset, batch_size=2, collate_fn=getattr(dataset, "collate_fn", None))
        torch.save(next(iter(loader)), temp / "batch.pt")
        for name, implementation in [("original", args.reference), ("minimal", root)]:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--implementation", str(implementation.resolve()),
                       "--config", str(args.config.resolve()), "--checkpoint", str(args.checkpoint.resolve()),
                       "--batch", str(temp / "batch.pt"), "--output", str(temp / f"{name}.pt")]
            subprocess.run(command, check=True, cwd=temp, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        original, minimal = [torch.load(temp / f"{name}.pt", weights_only=True) for name in ["original", "minimal"]]
        differences = {}
        for name in original:
            if not torch.equal(original[name], minimal[name]):
                raise AssertionError(f"{name} differs from original implementation")
            differences[name] = 0.0
        report = dict(experiment=config["experiment"], dataset=args.dataset,
                      checkpoint=str(args.checkpoint), reference=str(args.reference),
                      prediction_shape=list(minimal["prediction"].shape), max_absolute_difference=differences)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
