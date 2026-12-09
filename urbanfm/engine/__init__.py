"""UrbanFM / NAPL training and evaluation."""

__all__ = ["FoundationPretrainEngine"]


def __getattr__(name):
    if name == "FoundationPretrainEngine":
        from urbanfm.engine.foundation import FoundationPretrainEngine

        return FoundationPretrainEngine
    raise AttributeError(name)
