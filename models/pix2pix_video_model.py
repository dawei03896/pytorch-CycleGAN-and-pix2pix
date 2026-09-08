"""Loader shim so ``--model pix2pix_video`` resolves to :class:`Pix2PixVideoModel`.

The framework maps ``--model X`` to ``models/X_model.py`` and looks for a class
whose lowercase name equals ``X`` + ``model`` (underscores stripped).  The real
implementation lives in ``models/pix2pix_model_video.py`` (named to parallel
``pix2pix_model.py``); this file just re-exports it under the expected name.
"""
from models.pix2pix_model_video import Pix2PixVideoModel

__all__ = ['Pix2PixVideoModel']
