"""Game-independent environment dispatch."""


def get_backend(name):
    if name == "mario":
        from . import mario

        return mario
    raise ValueError(f"Unknown environment {name!r}")


def make_env(config):
    kwargs = config.copy()
    backend = get_backend(kwargs.pop("name"))
    return backend.MarioEnv(**kwargs)


def make_pixel_env(config):
    """Instantiate the isolated pixel-only interface without RAM rewards."""
    kwargs = config.copy()
    backend = get_backend(kwargs.pop("name"))
    return backend.PixelMarioEnv(**kwargs)
