"""Loaders for the public datasets used to build demand histories."""

from pharmascpy.data.medicare import load_series, national_series, save_series

__all__ = ["national_series", "load_series", "save_series"]
