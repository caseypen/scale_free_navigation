import importlib.metadata

try:
    __version__ = importlib.metadata.version("ir-sim")
except importlib.metadata.PackageNotFoundError:
    # This repository also ships a source-only copy of the simulator.
    __version__ = "0+vendored"
