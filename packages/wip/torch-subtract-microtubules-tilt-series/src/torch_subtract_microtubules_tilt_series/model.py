"""Microtubule density model: a radial profile plus the tubulin lattice."""

import torch
from torch_cubic_spline_grids import CubicBSplineGrid1d

from torch_subtract_microtubules_tilt_series.geometry import MicrotubuleGeometry
from torch_subtract_microtubules_tilt_series.lattice import (
    HARMONICS,
    Lattice,
    estimate_lattice,
)


class MicrotubuleModel(torch.nn.Module):
    """Density of every microtubule in a volume, at the voxels around its axis.

    For a voxel at arc length s and position x in its slice, with r and phi
    the polar coordinates of x - u(s),

        density = amplitude(s) * (profile(r) + lattice(r, phi, s))

    - profile: density as a function of distance from the axis, linear
      interpolation of values on bins of `bin_width` voxels over
      `[0, radius]`, tapered to zero at `radius`. One profile for all
      microtubules, or one each with `shared_profile=False`.
    - u(s): smooth displacement of the axis in the plane of the slice (cubic
      B-spline along each microtubule, voxels).
    - amplitude(s): smooth scale along each microtubule, 1 at initialisation.

    - lattice: zero until `init_lattice_from_volume`, then the first helical
      harmonics of the tubulin lattice (see the `lattice` module)

          sum_hm Re[P_hm(r) exp(i (2 pi h s' / repeat + m phi'))]

      with complex radial profiles P_hm per microtubule. s' and phi' are s
      and phi, corrected for the twist of the protofilaments and by a smooth
      shift along and rotation around the axis (cubic B-splines), which
      follow slow drifts of the lattice.

    Every term averages over the whole microtubule, so what is bound to it or
    inside it at some positions only is not part of the model.
    """

    def __init__(
        self,
        geometry: MicrotubuleGeometry,
        radius: float,
        bin_width: float = 0.5,
        control_spacing: float = 50.0,
        shared_profile: bool = True,
    ):
        super().__init__()
        self.geometry = geometry
        self.radius = radius
        self.bin_width = bin_width
        self.shared_profile = shared_profile
        n_profiles = 1 if shared_profile else geometry.n_microtubules
        self.profiles = torch.nn.Parameter(
            torch.zeros(n_profiles, int(radius / bin_width) + 1)
        )
        # real and imaginary parts of the radial profile of each harmonic
        self.lattice_profiles = torch.nn.Parameter(
            torch.zeros(
                geometry.n_microtubules, len(HARMONICS), 2, self.profiles.shape[1]
            )
        )
        self.lattice: Lattice | None = None
        lengths = torch.bincount(geometry.slice_label).tolist()
        self.displacement = torch.nn.ModuleList()
        self.lattice_shift = torch.nn.ModuleList()  # along the axis, voxels
        self.lattice_rotation = torch.nn.ModuleList()  # around it, radians
        self.amplitude = torch.nn.ModuleList()
        for n in lengths:
            resolution = max(2, round(n / control_spacing) + 1)
            self.displacement.append(CubicBSplineGrid1d(resolution, n_channels=2))
            self.lattice_shift.append(CubicBSplineGrid1d(resolution, n_channels=1))
            self.lattice_rotation.append(CubicBSplineGrid1d(resolution, n_channels=1))
            amplitude = CubicBSplineGrid1d(resolution, n_channels=1)
            amplitude.data = torch.ones_like(amplitude.data)
            self.amplitude.append(amplitude)
        self._lengths = lengths
        self.to(geometry.voxels.device)

    def _along(self, grids: torch.nn.ModuleList) -> torch.Tensor:
        """`(s, c)` value of one grid per microtubule at every slice."""
        device = self.geometry.voxels.device
        return torch.cat(
            [
                grid(torch.linspace(0, 1, n, device=device)[:, None])
                for grid, n in zip(grids, self._lengths, strict=True)
            ]
        )

    def axis(self) -> torch.Tensor:
        """`(s, 3)` zyx position of the displaced axis in each slice."""
        g = self.geometry
        u = self._along(self.displacement)
        return g.centre + torch.einsum("sk,skj->sj", u, g.frame)

    def polar(self) -> tuple[torch.Tensor, torch.Tensor]:
        """`(n,)` distance from, and angle around, the displaced axis."""
        g = self.geometry
        offset = g.radial - self._along(self.displacement)[g.slice_index]
        distance = (offset.square().sum(-1) + 1e-6).sqrt()
        return distance, torch.atan2(offset[:, 1], offset[:, 0] + 1e-6)

    def taper(self, distance: torch.Tensor) -> torch.Tensor:
        """Cosine taper over the outer 15% of the radius."""
        start = 0.85 * self.radius
        x = ((distance - start) / (self.radius - start)).clamp(0, 1)
        return 0.5 * (1 + torch.cos(torch.pi * x))

    def _label(self) -> torch.Tensor:
        """`(n,)` microtubule index of each voxel."""
        return self.geometry.slice_label[self.geometry.slice_index]

    def _interpolate(
        self, profiles: torch.Tensor, row: torch.Tensor | int, distance: torch.Tensor
    ) -> torch.Tensor:
        """Linear interpolation of `profiles[row]` at `distance`."""
        n_bins = profiles.shape[-1]
        position = (distance / self.bin_width).clamp(0, n_bins - 1 - 1e-4)
        i0 = position.floor().long()
        frac = position - i0
        flat = profiles.reshape(-1)
        i0 = row * n_bins + i0
        v0, v1 = flat[i0], flat[i0 + 1]
        return v0 + frac * (v1 - v0)

    def _lattice_phases(self, angle: torch.Tensor) -> list[torch.Tensor]:
        """`(n,)` phase of each harmonic at every voxel."""
        assert self.lattice is not None
        g, label = self.geometry, self._label()
        s = g.arc_length + self._along(self.lattice_shift)[g.slice_index, 0]
        angle = angle + self._along(self.lattice_rotation)[g.slice_index, 0]
        angle = angle - self.lattice.twist[label] * g.arc_length
        axial = 2 * torch.pi * s / self.lattice.repeat[label]
        return [h * axial + m * angle for h, m in self.lattice.orders]

    def forward(self) -> torch.Tensor:
        """`(n,)` model density at the voxels of the geometry."""
        distance, angle = self.polar()
        label = self._label()
        density = self._interpolate(
            self.profiles, 0 if self.shared_profile else label, distance
        )
        if self.lattice is not None:
            for i, phase in enumerate(self._lattice_phases(angle)):
                real, imag = self.lattice_profiles[:, i].unbind(1)
                density = density + self._interpolate(real, label, distance) * (
                    torch.cos(phase)
                )
                density = density - self._interpolate(imag, label, distance) * (
                    torch.sin(phase)
                )
        amplitude = self._along(self.amplitude)[self.geometry.slice_index, 0]
        return amplitude * density * self.taper(distance)

    def _bin_average(
        self, values: torch.Tensor, row: torch.Tensor | int, distance: torch.Tensor
    ) -> torch.Tensor:
        """`(rows, bins)` mean of values in bins of distance."""
        n_bins = self.profiles.shape[1]
        n_rows = 1 if isinstance(row, int) else self.geometry.n_microtubules
        bins = (distance / self.bin_width).round().long().clamp(max=n_bins - 1)
        zeros = torch.zeros(n_rows * n_bins, device=values.device)
        sums = zeros.index_add(0, row * n_bins + bins, values)
        counts = zeros.index_add(0, row * n_bins + bins, torch.ones_like(values))
        return (sums / counts.clamp_min(1)).view(n_rows, n_bins)

    @torch.no_grad()
    def init_profiles_from_volume(self, volume: torch.Tensor) -> None:
        """Mean density of `volume` binned by distance from the axis.

        The value at the outer edge is subtracted so the profile decays to
        zero, and the profiles are scaled to unit variance.
        """
        z, y, x = self.geometry.voxels.long().unbind(-1)
        row = 0 if self.shared_profile else self._label()
        profiles = self._bin_average(volume[z, y, x], row, self.polar()[0])
        n_edge = max(1, profiles.shape[1] // 10)
        profiles = profiles - profiles[:, -n_edge:].mean(-1, keepdim=True)
        self.profiles.data = profiles / profiles.std()

    @torch.no_grad()
    def init_lattice_from_volume(
        self,
        volume: torch.Tensor,
        pixel_spacing: float,
        n_protofilaments: int = 13,
        n_starts: int = 3,
    ) -> None:
        """Find the lattice in `volume` and start its profiles from there.

        Each profile is the mean of the density times exp(-i phase), binned by
        distance from the axis, on the scale of `profiles`.
        """
        z, y, x = self.geometry.voxels.long().unbind(-1)
        values = volume[z, y, x]
        distance, angle = self.polar()
        self.lattice = estimate_lattice(
            values,
            self.geometry,
            distance,
            angle,
            pixel_spacing,
            n_protofilaments=n_protofilaments,
            n_starts=n_starts,
        )
        # the volume is in its own units: least-squares scale to the profiles
        radial = self._bin_average(values, 0, distance)
        radial = radial - radial.mean()
        model = self.profiles.mean(0, keepdim=True)
        model = model - model.mean()
        scale = (radial * model).sum() / radial.square().sum()
        label = self._label()
        for i, phase in enumerate(self._lattice_phases(angle)):
            for part, wave in enumerate((torch.cos(phase), -torch.sin(phase))):
                self.lattice_profiles.data[:, i, part] = (
                    2 * scale * self._bin_average(values * wave, label, distance)
                )
