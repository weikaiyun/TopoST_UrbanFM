"""UrbanFM native-day forecasting with full-window statistics and global metrics."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from tqdm import tqdm

from urbanfm.data.normalization import calendar_instance_normalize, full_window_instance_normalize
from urbanfm.engine.foundation import FoundationPretrainEngine
from urbanfm.runtime import is_main_process


def prepare_native_batch(batch, device, *, calendar_embedding=False):
    """Keep original float32 targets and statistics; cast only the model input.

    Normalize over both days before hiding the future, as in original UrbanFM.
    Real zero observations participate in statistics. Missing measurements hide
    all their channels and are excluded from statistics across the full window.
    """
    x = batch["x"].to(device, dtype=torch.float32)
    if x.shape[-1] % 2:
        raise ValueError("native day-ahead windows must have equal history and future")
    horizon = x.shape[-1] // 2
    observed = batch["observed"].to(device).bool() & torch.isfinite(x[:, :1])
    if calendar_embedding:
        model_input, means, stds = calendar_instance_normalize(
            x, available_mask=observed, flow_dtype=torch.float32
        )
        model_input[:, :1, :, horizon:] = 0
    else:
        model_input, means, stds = full_window_instance_normalize(x, available_mask=observed)
        model_input[..., horizon:] = 0
    truth = x[:, :1, :, horizon:]
    valid = (observed[..., horizon:] & (truth > 0)
             & batch["score_nodes"].to(device).bool()[:, None, :, None])
    if not calendar_embedding:
        model_input = model_input.to(torch.bfloat16)
    return model_input, means, stds, truth, valid


class DayAheadMetrics:
    """Accumulate full-horizon errors by observation, never by batch/prefix."""

    def __init__(self, device="cpu"):
        self.totals = torch.zeros(5, device=device, dtype=torch.float64)

    def update(self, prediction, truth, valid):
        prediction, truth = prediction[valid].double(), truth[valid].double()
        if not torch.isfinite(prediction).all():
            raise ValueError("nonfinite prediction at an observed forecast target")
        error = (prediction - truth).abs()
        mape = truth > .001
        self.totals += torch.stack((error.sum(), error.square().sum(),
                                   error.new_tensor(error.numel()),
                                   (error[mape] / truth[mape]).sum(), mape.sum().double()))

    def compute(self):
        absolute, squared, count, relative, relative_count = self.totals.tolist()
        if not count:
            raise ValueError("forecast split has no finite observed positive targets")
        return {"masked_mae": absolute / count,
                "masked_rmse": math.sqrt(squared / count),
                "masked_mape": relative / relative_count if relative_count else float("nan"),
                "target_count": int(count), "mape_target_count": int(relative_count)}


class OpenCityPretrainEngine(FoundationPretrainEngine):
    """Same STFormer and checkpoint lifecycle; native days replace fixed lengths."""

    def _predict(self, batch):
        model_input, means, stds, truth, valid = prepare_native_batch(
            batch, self.device, calendar_embedding=self.calendar_embedding
        )
        prediction = self._forward_model(model_input).float()[..., -truth.shape[-1]:]
        return prediction * stds + means, truth, valid

    def _update_early_stopping(self, early_stopping, loss, checkpoint_dir=None):
        stop = super()._update_early_stopping(early_stopping, loss, checkpoint_dir)
        return stop if getattr(self.args, "early_stop", False) else False

    def _native_epoch(self, dataloader, *, optimizer=None, description="Train"):
        training = optimizer is not None
        self.model.train(training)
        total, count = 0., 0
        iterator = tqdm(dataloader, desc=description, disable=not is_main_process())
        distributed = dist.is_available() and dist.is_initialized()
        with torch.set_grad_enabled(training):
            for batch in iterator:
                prediction, truth, valid = self._predict(batch)
                selected = prediction[valid]
                if not torch.isfinite(selected).all():
                    raise ValueError("nonfinite prediction at an observed forecast target")
                local_count = valid.sum()
                error_sum = (selected - truth[valid]).abs().sum()
                global_count = local_count.detach().clone()
                if training and distributed:
                    dist.all_reduce(global_count)
                # DDP averages gradients. Weight by actual target counts across
                # ranks, including ranks whose local batch has no valid labels.
                scale = dist.get_world_size() if training and distributed else 1
                loss = error_sum * scale / global_count.clamp_min(1)
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    if getattr(self.args, "grad_norm", True):
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_value)
                    if global_count.item():
                        optimizer.step()
                total += error_sum.detach().item()
                count += local_count.item()
        # A rank can have no targets while others have some. Only reject a
        # globally empty epoch; all ranks still execute matching backward calls.
        global_count = torch.tensor(count, device=self.device, dtype=torch.int64)
        if distributed:
            dist.all_reduce(global_count)
        if not global_count.item():
            raise ValueError("forecast split contains no observed positive targets")
        return total, count

    def _pretrain_epoch(self, dataloader, optimizer, criterion, strategy, epoch):
        if strategy != "right_half":
            raise ValueError("OpenCity pretraining requires day-ahead masking")
        if hasattr(dataloader.batch_sampler, "set_epoch"):
            dataloader.batch_sampler.set_epoch(epoch)
        return self._native_epoch(dataloader, optimizer=optimizer, description=f"Pretrain {epoch + 1}")

    def _forecasting_epoch(self, dataloader, criterion, optimizer=None, description="Forecasting"):
        if optimizer is not None:
            epoch = getattr(self, "_tuning_epoch", 0)
            if hasattr(dataloader.batch_sampler, "set_epoch"):
                dataloader.batch_sampler.set_epoch(epoch)
            self._tuning_epoch = epoch + 1
        return self._native_epoch(dataloader, optimizer=optimizer, description=description)

    def dev_zero_shot_forecasting(self, test_dataloader, mask_strategy="right_half"):
        if mask_strategy != "right_half":
            raise ValueError("OpenCity evaluation requires day-ahead masking")
        self.model.eval()
        metrics = DayAheadMetrics(self.device)
        # As in the existing CLI, every rank evaluates the complete sequential
        # loader. Do not all-reduce duplicated evaluation observations.
        with torch.no_grad():
            for batch in tqdm(test_dataloader, desc="Day-ahead eval", disable=not is_main_process()):
                prediction, truth, valid = self._predict(batch)
                metrics.update(prediction, truth, valid)
        results = metrics.compute()
        for name, value in results.items():
            self.logger.info("%s: %s", name, value)
        return results
