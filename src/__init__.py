"""Glacier crevasse segmentation in synthetic SAR imagery (NumPy from scratch)."""
from .scene import Scene, generate_dataset, generate_scene

__all__ = ["Scene", "generate_scene", "generate_dataset"]
__version__ = "1.0.0"
