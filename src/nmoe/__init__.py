"""Nested-MoE. The export path uses only the Python standard library."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nested-moe")
except PackageNotFoundError:
    __version__ = "0.1.0"
