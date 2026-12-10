from . import blend_functions, blending, exotic_blending, hyper_blending, legacy
from .blending import BLENDING_MODES


def _build():
    if BLENDING_MODES.builtins:
        return
    blending.build_blending_modes(
        blending.SIMPLE_BLEND_FUNCTIONS,
        blending.PHOTOSHOP_BLEND_FUNCTIONS,
        exotic_blending.BLEND_FUNCTIONS,
        hyper_blending.BLEND_FUNCTIONS,
        legacy.BLEND_FUNCTIONS,
        blend_functions.BLEND_FUNCTIONS,
    )


_build()
del _build

__all__ = ("BLENDING_MODES",)
