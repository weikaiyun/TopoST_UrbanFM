"""Small end-to-end checks for forecast training, ownership and portable data preparation."""
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
import torch

from scripts.download_opencity import extract
from scripts import prepare_opencity
from urbanfm.data.opencity import OpenCityDataset
from urbanfm.data.foundation import LazyFoundationForecastDataset
from urbanfm.engine.opencity import DayAheadMetrics

ROOT = Path(__file__).resolve().parents[1]


def native_pool(root, pool, length):
    folder = root / f"opencity_{pool}_datasets" / "TrafficHZ"
    folder.mkdir(parents=True)
    values = (1 + np.arange(length * 3).reshape(length, 3) % 31).astype("float32")
    indices = np.asarray([[0, 1, 2] + [0] * 13])
    scores = np.asarray([[True] * 3 + [False] * 13])
    for name, array in {"values": values, "observed": np.ones_like(values, dtype=bool),
                        "calendar": np.zeros((length, 2), dtype="float32"),
                        "indices": indices, "score_nodes": scores}.items():
        np.save(folder / f"{name}.npy", array)
    meta = dict(schema_version=1, spatial_window=16, interpolation=False, resampling=False,
                clipping=False, history_steps=48, forecast_steps=48, interval_minutes=30,
                selected_shape=[length, 3], split_ratios=[1, 0, 0] if pool == "pretrain" else [0, 0, 1], patches=1)
    (folder / "metadata.json").write_text(json.dumps(meta))
    (folder.parent / "manifest.json").write_text(json.dumps(dict(schema_version=1,
        protocol="urbanfm_opencity_native_day", pool=pool, datasets=["TrafficHZ"])))


def metis_pool(root, pool, length):
    name = "toy_flow"
    folder = root / pool / name
    folder.mkdir(parents=True)
    values = (3 + np.arange(length * 4).reshape(length, 4) % 23).astype("float32")
    pd.DataFrame(values, index=pd.date_range("2020-01-01", periods=length, freq="5min"),
                 columns=["a", "b", "c", "d"]).to_pickle(folder / f"{name}_temporal.pkl")
    pd.DataFrame(dict(ID=["a", "b", "c", "d"], Latitude=[0., 1., 2., 3.], Longitude=[1., 2., 1., 3.])).to_pickle(folder / f"{name}_spatial.pkl")
    save_npz(folder / f"{name}_adjacency.npz", csr_matrix(np.ones((4, 4)) - np.eye(4)))
    for kind, value in {"index": [[0, 1, 2, 3], [2, 3, 0, 1]], "mask": [[1, 1, 0, 0]] * 2,
                        "core_index": [[0, 1], [2, 3]]}.items():
        with (folder / f"{kind}_16.pkl").open("wb") as f:
            pickle.dump(value, f)
    (folder / "partition_16.json").write_text(json.dumps(dict(generator="urbanfm.metis_one_hop", target_core_size=16, halo_hops=1)))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_zip_traversal_is_rejected_before_extract(self):
        path = self.root / "bad.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("good.txt", "good")
            z.writestr("../escape.txt", "bad")
        with self.assertRaises(ValueError):
            extract(path, self.root / "raw")
        self.assertFalse((self.root / "raw/good.txt").exists())

    def test_native_metrics_are_global_and_ignore_context_fill(self):
        metrics = DayAheadMetrics()
        prediction = torch.tensor([1., 6., 999.])
        truth = torch.tensor([2., 2., 2.])
        metrics.update(prediction, truth, torch.tensor([True, True, False]))
        metrics.update(torch.tensor([4.]), torch.tensor([2.]), torch.tensor([True]))
        result = metrics.compute()
        self.assertAlmostEqual(result["masked_mae"], 7 / 3)
        self.assertAlmostEqual(result["masked_rmse"], (21 / 3) ** .5)
        self.assertEqual(result["target_count"], 3)

    def test_opencity_prepare_roundtrip_and_integrity(self):
        assets = self.root / "assets"
        assets.mkdir()
        raw = self.root / "raw"
        raw.mkdir()
        values = np.arange(96 * 3, dtype="float32").reshape(96, 3)
        np.savez(raw / "TrafficHZ.npz", data=values)
        reference = self.root / "reference.npy"
        np.save(reference, values)
        record = dict(pool="pretrain", node_ids=["0", "1", "2"],
                      indices=[[0, 1, 2] + [0] * 13], score_nodes=[[True] * 3 + [False] * 13],
                      metadata=dict(selected_shape=[96, 3], dtype="float32", history_steps=48,
                                    forecast_steps=48, interval_minutes=30, split_ratios=[1, 0, 0], patches=1),
                      first512_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                      values_sha256=prepare_opencity.sha(reference))
        (assets / "opencity_partitions.json").write_text(json.dumps({"datasets": {"TrafficHZ": record}}))
        out = self.root / "out"
        with patch.object(prepare_opencity, "ROOT", self.root):
            prepare_opencity.prepare(raw, out)
            prepare_opencity.prepare(raw, out)
            data = OpenCityDataset(out / "opencity_pretrain_datasets", ["TrafficHZ"])
            self.assertEqual(len(data), 1)
            (out / "opencity_pretrain_datasets/TrafficHZ/values.npy").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                prepare_opencity.prepare(raw, out)

    def test_metis_evaluation_cache_is_external_and_core_unique(self):
        metis_pool(self.root, "eval", 300)
        cache = self.root / "cache"
        data = LazyFoundationForecastDataset(self.root / "eval", "toy_flow", 16, 24, 1,
                    [.6, .2, .2], include_topology=True, topology_k=4,
                    metis_context_mode="core", topology_graph_mode="local_knn",
                    use_baseline_ratio=True, k_days=7, cache_path=cache)
        self.assertEqual(data.node_count, 4)
        np.testing.assert_array_equal(np.sort(np.concatenate(data.spatial_indices)), np.arange(4))
        self.assertFalse((self.root / "eval/.urbanfm_cache").exists())
        self.assertTrue(cache.exists())

    def test_train_and_evaluate_both_backbones(self):
        native_pool(self.root, "pretrain", 96)
        native_pool(self.root, "eval", 96)
        metis_pool(self.root, "metis_full_pretrain_datasets", 61)
        metis_pool(self.root, "metis_eval_datasets", 300)
        for experiment in ["UrbanFM_OpenCity", "TopoST_UrbanFM_24", "TopoST_UrbanFM_48"]:
            with self.subTest(experiment=experiment):
                train = self.root / f"train_{experiment}"
                common = ["--data-root", str(self.root), "--device", "cpu", "--workers", "0", "--batch-size", "8"]
                command = [sys.executable, str(ROOT / "run.py")]
                result = subprocess.run(command + ["train", experiment, "--epochs", "1", "--output", str(train)] + common,
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue((train / "best_epochs/epoch_001.pth").is_file())
                evaluation = self.root / f"eval_{experiment}"
                result = subprocess.run(command + ["eval", experiment, "--checkpoint", str(train / "best.pth"),
                                        "--output", str(evaluation)] + common, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                scores = json.loads((evaluation / "results.json").read_text())
                self.assertTrue(all(np.isfinite(v) for row in scores.values() for v in row.values()))
                self.assertEqual(json.loads((evaluation / "manifest.json").read_text())["status"], "complete")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
