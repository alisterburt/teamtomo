"""Model microtubules in 3D and subtract them from cryo-ET tilt images.

After mt-subtract by Mart So-Last (https://github.com/mgflast/mt-subtract),
which applies the lattice subtraction of Chai, Rao & Zhang (2022,
https://doi.org/10.1016/j.jsb.2022.107897) to tilt series. This package shares
the aim, not the code: the lattice is modelled in 3D, not averaged per image.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-subtract-microtubules-tilt-series")
except PackageNotFoundError:
    __version__ = "uninstalled"

from torch_subtract_microtubules_tilt_series.geometry import (
    MicrotubuleGeometry,
    microtubule_geometry,
)
from torch_subtract_microtubules_tilt_series.lattice import Lattice, estimate_lattice
from torch_subtract_microtubules_tilt_series.model import MicrotubuleModel
from torch_subtract_microtubules_tilt_series.subtract import (
    model_microtubules,
    subtract_microtubules,
)
from torch_subtract_microtubules_tilt_series.trace import trace_microtubules

__all__ = [
    "Lattice",
    "MicrotubuleGeometry",
    "MicrotubuleModel",
    "estimate_lattice",
    "microtubule_geometry",
    "model_microtubules",
    "subtract_microtubules",
    "trace_microtubules",
]
