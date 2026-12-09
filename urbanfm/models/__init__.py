"""模型与优化组件注册表的公共入口。

注册表本身很轻量：只有在按名称访问或实例化时，才导入具体研究模型结构。
"""

from urbanfm.models.registry import (
    MODEL_REGISTRY,
    load_criterion,
    load_metrics,
    load_model,
    load_optimizer,
    load_scheduler,
)

__all__ = [
    "MODEL_REGISTRY",
    "load_criterion",
    "load_metrics",
    "load_model",
    "load_optimizer",
    "load_scheduler",
]
