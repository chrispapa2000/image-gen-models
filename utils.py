import importlib

def build_model(model_cfg):
    """Imports the class at model_cfg["class"] (e.g. "example_vae.VAE") and passes the other keys as kwargs."""
    kwargs = dict(model_cfg)
    module, name = kwargs.pop("class").rsplit(".", 1)
    return getattr(importlib.import_module(module), name)(**kwargs)

def exists(x):
    return x is not None