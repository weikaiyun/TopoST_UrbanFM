"""OpenCity source selections and native-resolution day-ahead protocol.

Selections follow ../OpenCity/conf/general_conf/pretrain.conf,
lib/data_process.py and scripts/opencity_zeroshot.sh. A window stride of one
advances one original observation; it never resamples the observations.
"""

from dataclasses import dataclass


PRETRAIN_DATASETS = (
    "CAD4-1", "CAD4-2", "CAD4-3", "CAD4-4", "CAD7-1", "CAD7-2", "CAD7-3",
    "CAD8-1", "CAD8-2", "CAD12-1", "CAD12-2", "PEMS08", "PEMS04", "PEMS_BAY",
    "METR_LA", "NYC_TAXI", "TrafficHZ", "TrafficZZ", "TrafficCD", "TrafficJN",
)
EVAL_RATIOS = {
    "PEMS07M": (0.5, 0.1, 0.4), "CAD3": (0.5, 0.1, 0.4),
    "CAD5": (0.5, 0.1, 0.4), "TrafficSH": (0.5, 0.1, 0.4),
    "CHI_TAXI": (0.2, 0.2, 0.6), "NYC_BIKE-3": (0.2, 0.2, 0.6),
}
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SourceSpec:
    name: str
    interval_minutes: int
    week_start: int  # OpenCity uses Monday=1, Sunday=7.
    start: int = 0
    stop: int | None = None
    node_first: bool = False
    day_start_minutes: int = 0
    weekday_only: bool = False

    @property
    def day_steps(self):
        return 1440 // self.interval_minutes


def source_spec(name: str, pool: str) -> SourceSpec:
    if pool not in {"pretrain", "eval"}:
        raise ValueError("pool must be pretrain or eval")
    allowed = PRETRAIN_DATASETS if pool == "pretrain" else EVAL_RATIOS
    if name not in allowed:
        raise ValueError(f"{name} is not in the OpenCity {pool} selection")
    if name.startswith("CAD"):
        if "-" in name:
            return SourceSpec(name, 5, 3, stop=60 * 288)
        return SourceSpec(name, 5, 7, start=60 * 288, stop=121 * 288)
    if name == "PEMS04":
        return SourceSpec(name, 5, 1)
    if name == "PEMS08":
        return SourceSpec(name, 5, 5)
    if name == "PEMS07M":
        return SourceSpec(name, 5, 2, weekday_only=True)
    if name == "METR_LA":
        return SourceSpec(name, 5, 4, stop=61 * 288)
    if name == "PEMS_BAY":
        return SourceSpec(name, 5, 7, stop=59 * 288)
    if name == "NYC_TAXI":
        return SourceSpec(name, 30, 5, stop=1827 * 48, node_first=True)
    if name == "CHI_TAXI":
        return SourceSpec(name, 30, 5, node_first=True)
    if name == "NYC_BIKE-3":
        return SourceSpec(name, 30, 3, start=1461 * 48, stop=1827 * 48)
    if name.startswith("Traffic"):
        return SourceSpec(name, 30, 1, day_start_minutes=1080)
    raise ValueError(f"unsupported OpenCity source: {name}")


def split_bounds(count: int, ratios, split: str, few_shot_ratio=1.0):
    """Use OpenCity's floor-of-tail-count rule, then window within the split."""
    train, val, test = ratios
    if min(ratios) < 0 or abs(train + val + test - 1) > 1e-8:
        raise ValueError("split ratios must be nonnegative and sum to one")
    train_end = count - int(count * (val + test))
    val_end = count - int(count * test)
    if split == "train":
        if not 0 < few_shot_ratio <= 1:
            raise ValueError("few_shot_ratio must be in (0,1]")
        return 0, min(train_end, int(count * few_shot_ratio))
    if split == "validation":
        return train_end, val_end
    if split == "test":
        return val_end, count
    raise ValueError(f"unsupported split {split}")
