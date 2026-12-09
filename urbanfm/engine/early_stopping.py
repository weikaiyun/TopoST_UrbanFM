"""基于损失的早停机制，并使用已发布的检查点格式。

``best_checkpoint.pth`` 只保存模型权重，不保存优化器和调度器状态，因为该工具
用于选择最优模型，而不是精确恢复一次被中断的训练。
"""

from __future__ import annotations

import math
from pathlib import Path

from urbanfm.checkpoints import save_model_checkpoint
from urbanfm.runtime import is_main_process


class EarlyStopping:
    """跟踪最优验证损失，并在连续未改善后停止训练。"""

    def __init__(self, patience=7, verbose=False, delta=0):
        """设置可容忍的连续未改善次数以及最小改善幅度。"""

        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = math.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        """根据一次验证结果更新状态，并在改善时保存检查点。

        将损失取负，使“得分越大越好”同时保持损失语义；相等或小于 ``delta`` 的
        微小变化都会被视为未改善。
        """

        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if is_main_process():
                print(
                    f"EarlyStopping counter: {self.counter} out of {self.patience}"
                )
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        """写入当前 state dict，并记录对应验证损失。"""

        if is_main_process():
            if self.verbose:
                print(
                    "Validation loss decreased "
                    f"({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ..."
                )
            save_model_checkpoint(model, Path(path) / "best_checkpoint.pth")
        self.val_loss_min = val_loss


__all__ = ["EarlyStopping"]
