"""UrbanFM 掩码重建预训练与零样本评估。

本模块负责“训练协议”，不负责数据集构造或模型定义。
:mod:`urbanfm.data.foundation` 产生的批次布局为 ``[批次, 通道, 节点, 时间]``；
通道 0 是需要重建的数值，其余通道是日历协变量。引擎先在完整窗口上归一化，
再隐藏部分数值，预测流量通道，并且仅在隐藏位置计算损失。

预训练、少样本微调、预测及插补共用同一个模型与数值协议。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from urbanfm.checkpoints import (
    epoch_checkpoint_path,
    load_model_checkpoint,
    save_model_checkpoint,
)
from urbanfm.data.normalization import (
    baseline_ratio_instance_normalize,
    calendar_instance_normalize,
    full_window_instance_normalize,
)
from urbanfm.engine.early_stopping import EarlyStopping
from urbanfm.engine.masking import (
    apply_mask,
    denormalize_flow,
    mask_data,
    normalize_and_mask,
)
from urbanfm.models.registry import (
    load_criterion,
    load_metrics,
    load_model,
    load_optimizer,
    load_scheduler,
)
from urbanfm.runtime import is_main_process


class FoundationPretrainEngine:
    """协调基础 backbone 优化以及下游零样本评估。

    模型始终接收和返回四维张量，输出为单通道 ``[B, 1, N, T]``。将数据、掩码、
    模型构造和运行编排拆分到不同模块，可以让数值协议清晰且可独立测试。
    """

    def __init__(self, args):
        """保存公共运行参数，并构造配置指定的模型。"""

        self.args = args
        self.saving_path = args.saving_path
        self.use_multi_gpu = args.use_multi_gpu
        self.device_ids = args.device_ids
        self.device = args.device
        self.logger = args.logger
        self.epochs = args.epochs
        self.model_name = args.model_name
        self.clip_grad_value = args.clip_grad_value
        self.mask_ratio = args.mask_ratio
        self.model = self._build_model()
        if self.use_baseline_ratio:
            self.logger.info(
                "Baseline ratio enabled: previous %d daily slots before sample start; "
                "neutral fallback=1, clip=[0.1,10], masked with observations",
                args.k_days,
            )
        if self.calendar_embedding:
            self.logger.info(
                "Calendar embeddings enabled: 288 daily slots, 7 weekdays; "
                "calendar visible throughout window; observation full-window statistics"
            )

    def _build_model(self):
        """以 bfloat16 构造模型，并按运行方式添加并行包装。

        仅 torchrun 启动的进程使用 ``DistributedDataParallel``；单进程控制多张
        GPU 时使用 ``DataParallel``；CPU 和单 GPU 直接使用普通模型。先转换设备
        与数据类型、再进行包装，保证各副本参数类型和原训练逻辑一致。
        """

        model = load_model(self.model_name, self.args)
        model = model.to(self.device).to(torch.bfloat16)
        if self.args.distributed:
            return DistributedDataParallel(
                model, device_ids=[self.args.local_rank]
            )
        if (
            self.use_multi_gpu
            and self.device != torch.device("cpu")
            and len(self.device_ids) > 1
        ):
            return nn.DataParallel(
                model,
                device_ids=self.args.device_ids,
                output_device=self.device,
            )
        return model

    def _prepare_topology(self, adjacency, structural_features, spectral_positions=None):
        """Move an optional batched patch topology to the model device/dtype."""

        if adjacency is None and structural_features is None:
            return None
        if adjacency is None or structural_features is None:
            raise ValueError(
                "adjacency and structural_features must be provided together"
            )
        topology = (
            adjacency.to(self.device).to(torch.bfloat16),
            structural_features.to(self.device).to(torch.bfloat16),
        )
        if spectral_positions is not None:
            topology += (spectral_positions.to(self.device, dtype=torch.float32),)
        return topology

    def _forward_model(self, model_input, topology=None, valid_mask=None):
        """Call either the plain STFormer or topology-conditioned NAPL contract."""

        if topology is None:
            if valid_mask is not None:
                raise ValueError("padded METIS inputs require NAPL topology")
            return self.model(model_input)
        if len(topology) == 3:
            adjacency, structural_features, positions = topology
            return self.model(
                model_input,
                adjacency,
                structural_features,
                valid_mask=valid_mask,
                spectral_positions=positions,
            )
        if valid_mask is not None:
            return self.model(model_input, *topology, valid_mask=valid_mask)
        return self.model(model_input, *topology)

    def load_checkpoint(self, checkpoint_path):
        """恢复检查点，不受其保存时是否使用 DP/DDP 的影响。"""

        loaded_path = load_model_checkpoint(self.model, checkpoint_path, self.device)
        self.logger.info("Loaded checkpoint: %s", loaded_path)

    def _select_optimizer(self):
        """按照合并后的 JSON/CLI 配置创建优化器。"""

        return load_optimizer(
            self.model,
            self.args.optimizer_name,
            self.args.learning_rate,
            self.args.weight_decay,
        )

    def _select_scheduler(self, optimizer):
        """返回配置指定的学习率调度器；未启用时返回 ``None``。"""

        return load_scheduler(optimizer, self.args.scheduler_name, self.args)

    def _select_criterion(self):
        """返回本次运行配置的重建损失函数。"""

        return load_criterion(self.args.criterion_name)

    def _select_forecasting_metrics(self):
        """将预测指标名称解析为可调用对象。"""

        return load_metrics(self.args.forecasting_metric_name)


    @property
    def calendar_embedding(self):
        return getattr(getattr(self, "args", None), "calendar_embedding", False)

    @property
    def use_baseline_ratio(self):
        return getattr(getattr(self, "args", None), "use_baseline_ratio", False)

    def _prepare_input(self, x):
        """Keep calendars precise while retaining the released observation dtype."""
        if self.calendar_embedding:
            x = x.to(self.device)
            return torch.cat((x[:, :1].to(torch.bfloat16).float(), x[:, 1:].float()), dim=1)
        return x.to(self.device).to(torch.bfloat16)

    def instance_normalize(self, x, observed_mask=None, valid_mask=None):
        """按完整窗口归一化；保留旧参数 observed_mask，但不用于统计。"""

        if self.use_baseline_ratio:
            return baseline_ratio_instance_normalize(
                x, calendar_embedding=self.calendar_embedding, valid_mask=valid_mask
            )
        normalize = calendar_instance_normalize if self.calendar_embedding else full_window_instance_normalize
        return normalize(x, valid_mask=valid_mask)

    def instance_denormalize_flow(self, pred_norm, means, stds):
        """将归一化后的单通道预测还原到原始数据尺度。"""

        return denormalize_flow(pred_norm, means, stds)

    def mask_data(self, x_norm, strategy=None, valid_mask=None):
        """将已归一化批次中的隐藏位置置零。"""

        return mask_data(
            x_norm, self.mask_ratio, strategy, valid_mask,
            calendar_embedding=self.calendar_embedding,
        )

    def normalize_and_mask(self, x, strategy=None, valid_mask=None):
        """先按完整窗口归一化，再将选中的隐藏位置置零。"""

        return normalize_and_mask(
            x, ratio=self.mask_ratio, strategy=strategy, valid_mask=valid_mask,
            calendar_embedding=self.calendar_embedding,
            use_baseline_ratio=self.use_baseline_ratio,
        )

    def _average_epoch_loss(self, total_loss, n_batch):
        """计算跨全部分布式 rank、按批次数加权的 epoch 平均损失。

        同时规约损失总和与批次数，保证 rank 的批次数不同时仍按实际批次总数
        计算。非分布式运行沿用相同公式。
        """

        stats = torch.tensor(
            [total_loss, n_batch],
            dtype=torch.float64,
            device=self.device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        return (stats[0] / stats[1].clamp_min(1)).item()

    def _update_early_stopping(self, early_stopping, loss, checkpoint_dir=None):
        """由 rank 0 保存检查点，并广播是否早停的决定。

        只有 rank 0 写文件。广播一个整数可保证所有 DDP 工作进程同时退出 epoch
        循环，避免部分进程继续进入下一次集合通信而发生死锁。
        """

        should_stop = False
        if is_main_process():
            output_dir = self.saving_path if checkpoint_dir is None else checkpoint_dir
            early_stopping(loss, self.model, output_dir)
            should_stop = early_stopping.early_stop
        if dist.is_available() and dist.is_initialized():
            decision = torch.tensor(
                int(should_stop), dtype=torch.int32, device=self.device
            )
            dist.broadcast(decision, src=0)
            should_stop = bool(decision.item())
        return should_stop

    def _save_epoch_checkpoint(self, epoch):
        """由 rank 0 保存一个使用一开始编号的 epoch 权重快照。"""

        if not getattr(self.args, "save_every_epoch", True) or not is_main_process():
            return None
        exported_checkpoint = getattr(self.args, "checkpoint", None)
        if exported_checkpoint:
            checkpoint_path = epoch_checkpoint_path(exported_checkpoint, epoch + 1)
        else:
            checkpoint_path = (
                Path(self.saving_path).expanduser().resolve()
                / "epoch_checkpoints"
                / f"epoch_{epoch + 1:03d}.pth"
            )
        saved_path = save_model_checkpoint(self.model, checkpoint_path)
        self.logger.info("Saved epoch checkpoint: %s", saved_path)
        return saved_path

    @staticmethod
    def _reconstruction_loss_mask(mask, spatial_mask=None, valid_mask=None):
        """Supervise hidden score nodes, excluding fixed fill rows and METIS halos."""

        if spatial_mask is None:
            if valid_mask is not None:
                raise ValueError("METIS reconstruction loss requires a core spatial_mask")
            return mask
        score_mask = mask & spatial_mask.bool()
        if valid_mask is not None:
            score_mask = score_mask & valid_mask[:, None, :, None]
        return score_mask

    def _pretrain_epoch(self, dataloader, optimizer, criterion, strategy, epoch):
        """执行一个重建 epoch，并返回本地损失总和与批次数。

        损失只计算通道 0 的隐藏计分节点，排除固定补齐和 METIS 邻居/人工 padding。
        ``zero_grad -> backward -> step`` 的顺序属于可复现协议，因此在此显式保留。
        """

        sampler = getattr(dataloader, "batch_sampler", None)
        if not hasattr(sampler, "set_epoch"):
            sampler = getattr(dataloader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        self.model.train()
        total_loss = 0.0
        batch_count = 0
        iterator = (
            tqdm(dataloader, desc=f"Pretrain Epoch {epoch + 1}")
            if is_main_process()
            else dataloader
        )
        for batch in iterator:
            topology = None
            valid_mask = None
            spatial_mask = None
            if isinstance(batch, dict):
                valid_mask = batch["valid_mask"].to(self.device).bool()
                spatial_mask = batch["spatial_mask"].to(self.device).bool()
                topology = self._prepare_topology(
                    batch["adjacency"],
                    batch["structural_features"],
                    batch.get("spectral_positions"),
                )
                batch = batch["x"]
            elif isinstance(batch, (tuple, list)):
                if len(batch) == 2:
                    batch, spatial_mask = batch
                elif len(batch) == 4:
                    batch, spatial_mask, adjacency, structural_features = batch
                    topology = self._prepare_topology(adjacency, structural_features)
                elif len(batch) == 3:
                    batch, adjacency, structural_features = batch
                    topology = self._prepare_topology(adjacency, structural_features)
                else:
                    raise ValueError(
                        "pretraining batches must contain (x, spatial_mask), "
                        "(x, adjacency, structural_features), or "
                        "(x, spatial_mask, adjacency, structural_features)"
                    )
                if spatial_mask is not None:
                    spatial_mask = spatial_mask.to(self.device).bool()
            # 日历分支保留日历精度，观测值及模型计算仍使用 bfloat16。
            x = self._prepare_input(batch)
            model_input, mask, means, stds = self.normalize_and_mask(
                x, strategy=strategy, valid_mask=valid_mask
            )
            score_mask = self._reconstruction_loss_mask(mask, spatial_mask, valid_mask)
            has_targets = bool(score_mask.any())
            distributed = dist.is_available() and dist.is_initialized()
            if not has_targets and not distributed:
                continue
            prediction_normalized = self._forward_model(model_input, topology, valid_mask)
            # 配置中的损失函数作用于还原后的原始数值尺度。
            prediction = self.instance_denormalize_flow(
                prediction_normalized, means, stds
            )
            truth = x[:, 0:1, :, :].to(torch.bfloat16)
            # An empty local target set must still join DDP backward collectives.
            loss = (
                criterion(prediction[score_mask], truth[score_mask])
                if has_targets else prediction.float().sum() * 0
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if has_targets:
                total_loss += loss.item()
                batch_count += 1
        return total_loss, batch_count

    def _unpack_forecasting_batch(self, batch):
        """Move a downstream forecasting batch and optional topology to device."""

        if isinstance(batch, dict):
            x, spatial_mask = batch["x"], batch["spatial_mask"]
            topology = self._prepare_topology(
                batch["adjacency"],
                batch["structural_features"],
                batch.get("spectral_positions"),
            )
        elif len(batch) == 2:
            x, spatial_mask = batch
            topology = None
        elif len(batch) == 4:
            x, spatial_mask, adjacency, structural_features = batch
            topology = self._prepare_topology(adjacency, structural_features)
        else:
            raise ValueError(
                "forecasting batches must contain 2 values, or 4 with topology"
            )
        return (
            self._prepare_input(x),
            spatial_mask.to(self.device).bool(),
            topology,
        )



    def pretrain(self, pretrain_dataloader):
        """右半段重建预训练；按训练损失早停并保存逐轮与最佳权重。"""

        optimizer = self._select_optimizer()
        scheduler = self._select_scheduler(optimizer)
        criterion = self._select_criterion()
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        for epoch in range(self.args.epochs):
            total_loss, batch_count = self._pretrain_epoch(
                pretrain_dataloader,
                optimizer,
                criterion,
                "right_half",
                epoch,
            )
            average_loss = self._average_epoch_loss(total_loss, batch_count)
            self.logger.info(
                "[Epoch %s] Pretrain Loss: %.4f", epoch + 1, average_loss
            )
            self._save_epoch_checkpoint(epoch)
            if self._update_early_stopping(early_stopping, average_loss):
                if is_main_process():
                    print("Early stopping")
                break
            if scheduler is not None:
                scheduler.step()
        return os.path.join(self.saving_path, "best_checkpoint.pth")

    def dev_zero_shot_forecasting(
        self, test_dataloader, mask_strategy="right_half"
    ):
        """评估隐藏的未来半段，固定分区补齐与 METIS halo/padding 均不计分。"""

        metrics = self._select_forecasting_metrics()
        self.model.eval()
        predictions = []
        truths = []
        with torch.no_grad():
            for batch in test_dataloader:
                valid_mask = None
                if isinstance(batch, dict):
                    if mask_strategy != "right_half":
                        raise ValueError("METIS forecasting evaluation requires right_half masking")
                    valid_mask = batch["valid_mask"].to(self.device).bool()
                    x, spatial_mask, topology = self._unpack_forecasting_batch(batch)
                elif len(batch) == 2:
                    x, spatial_mask = batch
                    topology = None
                elif len(batch) == 4:
                    x, spatial_mask, adjacency, structural_features = batch
                    topology = self._prepare_topology(
                        adjacency, structural_features
                    )
                else:
                    raise ValueError(
                        "forecasting batches must contain 2 values, or 4 with topology"
                    )
                x = self._prepare_input(x)
                spatial_mask = spatial_mask.to(self.device).bool()

                model_input, mask, means, stds = self.normalize_and_mask(
                    x, strategy=mask_strategy, valid_mask=valid_mask
                )
                prediction = self._forward_model(model_input, topology, valid_mask)
                if valid_mask is not None:
                    prediction = self.instance_denormalize_flow(prediction, means, stds)
                    # Keep each core node once; ragged batch widths must not
                    # dilute metrics with artificial zero-error halo/pad rows.
                    core = spatial_mask[..., 0].bool() & valid_mask[:, None, :]
                    horizon = x.shape[-1] // 2
                    predictions.append(prediction[..., -horizon:][core].cpu().float())
                    truths.append(x[:, 0:1, :, -horizon:][core].cpu().float())
                    continue
                prediction = self.instance_denormalize_flow(prediction, means, stds)
                truth = x[:, 0:1, :, :]
                # Remove fill rows instead of counting artificial zero errors.
                # Each retained forecasting row contains one prediction horizon.
                score_mask = mask & spatial_mask
                horizon = x.shape[-1] // 2
                predictions.append(prediction[score_mask].reshape(-1, horizon))
                truths.append(truth[score_mask].reshape(-1, horizon))

        if not predictions:
            raise ValueError("forecasting evaluation contains no batches")
        prediction = torch.concatenate(predictions, axis=0).to(torch.float32)
        truth = torch.concatenate(truths, axis=0).to(torch.float32)
        results = {}
        for metric in metrics:
            prefix_scores = []
            for index in range(prediction.shape[-1]):
                prefix_scores.append(
                    metric(
                        prediction[..., : index + 1],
                        truth[..., : index + 1],
                    )
                    .detach()
                    .cpu()
                )
            value = float(np.mean(prefix_scores))
            results[metric.__name__] = value
            self.logger.info("%s : %s", metric.__name__, value)
        return results



__all__ = ["FoundationPretrainEngine"]
