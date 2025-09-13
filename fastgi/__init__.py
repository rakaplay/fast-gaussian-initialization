# fastgi/__init__.py

"""
fastgi - Fast Gaussian Initialization

A library for fast CPU-based initialization of 3D Gaussian Splatting models.
"""

# Импортируем классы и функции из подмодулей
from .config import PlyConfig, FitConfig, RenderConfig
from .io import PlyFile, save_gaussians # plyfile_parser - это внутренний парсер, его не экспортируем
from .core import Fit
from .viz import view_ply
# from .render import render_gaussians # render_gaussians используется внутри Fit.test_render, так что его напрямую не экспортируем

__version__ = "0.1.0"