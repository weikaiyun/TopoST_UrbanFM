"""Train or evaluate one of the three fixed main-table configurations."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("UrbanFM_OpenCity", "TopoST_UrbanFM_24", "TopoST_UrbanFM_48")
EVAL_EPOCHS = {"UrbanFM_OpenCity": 1, "TopoST_UrbanFM_24": 9, "TopoST_UrbanFM_48": 3}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("experiment", choices=EXPERIMENTS)
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    p.add_argument("--checkpoint", type=Path, help="override checkpoints/<experiment>/epoch_NNN.pth")
    p.add_argument("--output", type=Path, help="new output directory (must not already exist)")
    p.add_argument("--device", default="cuda:0", help="cpu or cuda:N; explicit, no automatic GPU selection")
    p.add_argument("--datasets", default="all", help="comma-separated target names")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--workers", type=int, default=1)
    return p


def make_args(options):
    import torch
    from urbanfm.runtime import initialize_logging

    config_path = ROOT / "configs" / f"{options.experiment}.json"
    if options.mode == "eval" and options.checkpoint is None:
        options.checkpoint = ROOT / "checkpoints" / options.experiment / f"epoch_{EVAL_EPOCHS[options.experiment]:03d}.pth"
    config = json.loads(config_path.read_text())
    for key in ("batch_size", "epochs", "seed"):
        if getattr(options, key) is not None:
            config[key] = getattr(options, key)
    for key in ("pretrain_data_path", "downstream_forecasting_data_path"):
        config[key] = str(options.data_root.resolve() / Path(config[key]).name)
    if options.mode == "eval" and (options.checkpoint is None or not options.checkpoint.is_file()):
        raise ValueError("eval requires an existing --checkpoint")
    if config["batch_size"] < 1 or config["epochs"] < 1 or options.workers < 0:
        raise ValueError("batch size and epochs must be positive; workers must be nonnegative")
    device = torch.device(options.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("supported devices: cpu and cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; install the CUDA PyTorch build or use --device cpu")
        torch.cuda.set_device(device)
    output = options.output or ROOT / "runs" / f"{options.experiment}_{options.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    args = argparse.Namespace(**config)
    args.device, args.saving_path = device, str(output)
    args.use_multi_gpu, args.distributed, args.device_ids = False, False, []
    args.calendar_embedding = False
    args.use_baseline_ratio = options.experiment != "UrbanFM_OpenCity"
    args.k_days = 7
    args.pin_memory = device.type == "cuda"
    args.num_workers, args.prefetch_factor = options.workers, 2
    args.forecasting_datasets = options.datasets
    args.pretrain_cache_path = str(options.data_root.resolve() / ".cache" / "pretrain")
    args.evaluation_cache_path = str(options.data_root.resolve() / ".cache" / "eval")
    args.save_every_epoch = True
    args.checkpoint = str(output / "best.pth") if options.mode == "train" else str(options.checkpoint.resolve())
    initialize_logging(args)
    manifest = {"experiment": options.experiment, "mode": options.mode, "config": config,
                "device": str(device), "workers": options.workers, "datasets": options.datasets,
                "normalization": "full history + future window statistics, then hide the future",
                "status": "running"}
    if options.mode == "eval":
        manifest.update(checkpoint=args.checkpoint, checkpoint_sha256=hashlib.sha256(options.checkpoint.read_bytes()).hexdigest())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return args, output, manifest


def main(argv=None):
    options = parser().parse_args(argv)
    import torch
    from urbanfm.data.loaders import FoundationDataModule
    from urbanfm.data.opencity import OpenCityDataModule
    from urbanfm.engine.foundation import FoundationPretrainEngine
    from urbanfm.engine.opencity import OpenCityPretrainEngine
    from urbanfm.runtime import seed_everything

    args, output, manifest = make_args(options)
    try:
        seed_everything(args.seed)
        native = options.experiment == "UrbanFM_OpenCity"
        data = (OpenCityDataModule if native else FoundationDataModule)(args)
        engine = (OpenCityPretrainEngine if native else FoundationPretrainEngine)(args)
        if options.mode == "train":
            best = Path(engine.pretrain(data.pretrain_loader()))
            if best.resolve() != Path(args.checkpoint).resolve():
                shutil.copy2(best, args.checkpoint)
            manifest["best_checkpoint"] = args.checkpoint
        else:
            engine.load_checkpoint(args.checkpoint)
            results = {}
            for name, loader in data.forecasting_test_loaders().items():
                scores = engine.dev_zero_shot_forecasting(loader)
                results[name] = {"MAE": scores["masked_mae"], "RMSE": scores["masked_rmse"],
                                 "MAPE_percent": 100 * scores["masked_mape"]}
                print(name, results[name], flush=True)
                (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            manifest["results"] = results
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        torch.cuda.empty_cache()
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
