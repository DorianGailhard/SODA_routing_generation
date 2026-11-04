"""Inference and multiprocessing runtime infrastructure."""

__all__ = ["InferenceServer"]


def __getattr__(name):
    if name == "InferenceServer":
        from .inference_server import InferenceServer

        return InferenceServer
    raise AttributeError(name)
