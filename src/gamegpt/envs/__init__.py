"""Game-independent environment dispatch."""


def adapter(name):
    if name == "mario":
        from . import mario

        return mario
    raise ValueError(f"Unknown environment {name!r}")


def make(config):
    kwargs = config.copy()
    backend = adapter(kwargs.pop("name"))
    return backend.Env(**kwargs)


def screen_adapter(name):
    if name == "mario":
        from . import mario_screen

        return mario_screen
    raise ValueError(f"No display interface for {name!r}")


def make_screen(config):
    """Choose the isolated display interface, never the reward-producing Env."""
    kwargs = config.copy()
    name = kwargs.pop("name")
    if "validation_stage" in kwargs:
        return adapter(name).ValidationScreen(**kwargs)
    return screen_adapter(name).Screen(**kwargs)
