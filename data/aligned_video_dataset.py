"""Loader shim so ``--dataset_mode aligned_video`` resolves to :class:`AlignedVideoDataset`.

The framework maps ``--dataset_mode X`` to ``data/X_dataset.py`` and looks for a
class whose lowercase name equals ``X`` + ``dataset`` (underscores stripped).
The real implementation lives in ``data/eyebags_dataset_video.py`` (named to
parallel ``data/eyebags_dataset.py``); this file just re-exports it under the
expected name.
"""
# from data.eyebags_dataset_video import AlignedVideoDataset
from data.wrinkle_dataset_video import AlignedVideoDataset

__all__ = ['AlignedVideoDataset']
