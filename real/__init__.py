"""RealMan teleoperation modules."""


def __getattr__(name):
    if name == "RealManInterface":
        from .realman_interface import RealManInterface

        return RealManInterface
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["RealManInterface"]
