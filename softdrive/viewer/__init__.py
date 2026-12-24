"""pygame viewer. The only part of SoftDrive that imports pygame, so it can be swapped out."""
from .app import ViewerApp

__all__ = ["ViewerApp"]
