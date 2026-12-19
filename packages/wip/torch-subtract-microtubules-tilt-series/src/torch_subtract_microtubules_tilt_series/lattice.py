"""Find the tubulin lattice of each microtubule in a tomogram.

The wall of a microtubule with N protofilaments and an S-start monomer helix
is periodic: its density is a sum of helical harmonics

    P_hm(r) exp(i (2 pi h s / repeat + m phi)),    m = hand * S * h + N * k

with s the arc length along the axis, phi the angle around it and h, k
integers. At the 20-40 A resolution of a tilt series only the first few count:
the protofilaments (h, k) = (0, 1), and the two strongest terms of the 41 A
monomer layer line, (1, 0) and (1, -1). For N = 13, S = 3 their orders are
|m| = 13, 3 and 10.
"""

from dataclasses import dataclass

import torch

from torch_subtract_microtubules_tilt_series.geometry import MicrotubuleGeometry

# (h, k) of the modelled harmonics
HARMONICS = ((0, 1), (1, 0), (1, -1))


@dataclass
class Lattice:
    """Lattice parameters of every microtubule.

    Attributes
    ----------
    repeat: torch.Tensor
        `(n_microtubules,)` axial monomer repeat, in voxels.
    twist: torch.Tensor
        `(n_microtubules,)` rotation of the protofilaments around the axis,
        in radians per voxel of arc length (0 for straight protofilaments).
    hand: int
        Sign of the monomer helix in the frame of the geometry. It depends on
        the handedness of the tomogram, and is common to all microtubules.
    n_protofilaments: int
        Number of protofilaments N.
    n_starts: int
        Number of starts S of the monomer helix.
    """

    repeat: torch.Tensor
    twist: torch.Tensor
    hand: int
    n_protofilaments: int = 13
    n_starts: int = 3

    @property
    def orders(self) -> tuple[tuple[int, int], ...]:
        """`(h, m)` of each modelled harmonic."""
        return _orders(self.hand, self.n_protofilaments, self.n_starts)


def _orders(
    hand: int, n_protofilaments: int, n_starts: int
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (h, hand * (n_starts * h + n_protofilaments * k)) for h, k in HARMONICS
    )


def estimate_lattice(
    values: torch.Tensor,
    geometry: MicrotubuleGeometry,
    distance: torch.Tensor,
    angle: torch.Tensor,
    pixel_spacing: float,
    n_protofilaments: int = 13,
    n_starts: int = 3,
    repeat_range: tuple[float, float] = (38.5, 44.0),
    max_twist: float = 2e-4,
    repeat_tolerance: float = 0.01,
    wall: tuple[float, float] = (85.0, 135.0),
) -> Lattice:
    """Find the repeat, twist and hand with the most power in the harmonics.

    Parameters
    ----------
    values: torch.Tensor
        `(n,)` tomogram density at the voxels of `geometry`.
    geometry: MicrotubuleGeometry
        Voxels around the microtubule axes.
    distance, angle: torch.Tensor
        `(n,)` distance from the axis in voxels, and angle around it.
    pixel_spacing: float
        Voxel size in Angstroms.
    n_protofilaments, n_starts: int
        Lattice type; 13 protofilaments, 3 starts for most microtubules in
        cells.
    repeat_range: tuple[float, float]
        Range of monomer repeats searched, in Angstroms. The repeat is about
        41 A, but the search allows for errors in the pixel size.
    max_twist: float
        Largest protofilament twist searched, in radians per Angstrom.
    repeat_tolerance: float
        Largest relative difference between the repeat of a microtubule and
        the length-weighted median of all. It keeps short microtubules, whose
        own maximum is uncertain, from locking on to noise.
    wall: tuple[float, float]
        Distances from the axis that contain the wall, in Angstroms.

    Returns
    -------
    lattice: Lattice
    """
    g = geometry
    in_wall = (distance * pixel_spacing > wall[0]) & (
        distance * pixel_spacing < wall[1]
    )
    index, angle = g.slice_index[in_wall], angle[in_wall]
    n_slices = len(g.slice_label)

    def average(x: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros(n_slices, device=x.device)
        counts = zeros.index_add(0, index, torch.ones_like(x)).clamp_min(1)
        return zeros.index_add(0, index, x) / counts

    density = values[in_wall]
    density = density - average(density)[index]
    candidates = {}
    for hand in (1, -1):
        orders = _orders(hand, n_protofilaments, n_starts)
        # angular Fourier coefficient of order m in each slice, on the CPU
        series = [
            torch.complex(
                average(density * torch.cos(m * angle)),
                average(-density * torch.sin(m * angle)),
            ).cpu()
            for _, m in orders
        ]
        frequencies, all_twists, scores, lengths = [], [], [], []
        for label in range(g.n_microtubules):
            own = (g.slice_label == label).cpu()
            s = torch.arange(int(own.sum())).float()
            # step sizes that move the phase by < 1 rad over the length
            length = len(s) * pixel_spacing
            lo, hi = 1 / repeat_range[1], 1 / repeat_range[0]
            n_f = int((hi - lo) * 2 * torch.pi * length) + 2
            n_t = int(2 * max_twist * n_protofilaments * length) + 1
            frequency = torch.linspace(lo, hi, n_f) * pixel_spacing
            twist = torch.linspace(-1, 1, 2 * (n_t // 2) + 1) * max_twist
            twist = twist * pixel_spacing
            score = torch.zeros(n_f, len(twist))
            for (h, m), x in zip(orders, series, strict=True):
                phase = 2 * torch.pi * h * frequency[:, None] * s  # (f, s)
                demodulated = x[own] * torch.exp(-1j * phase)
                rotation = torch.exp(-1j * m * twist[:, None] * s)  # (t, s)
                score += (demodulated @ rotation.T).abs().square() / len(s) ** 2
            frequencies.append(frequency)
            all_twists.append(twist)
            scores.append(score)
            lengths.append(len(s))

        # search again near the repeat that most of the total length agrees on
        first = torch.stack(
            [f[sc.amax(1).argmax()] for f, sc in zip(frequencies, scores, strict=True)]
        )
        consensus = first.repeat_interleave(torch.tensor(lengths)).median()
        repeats, twists, total = [], [], 0.0
        for frequency, twist, score, n in zip(
            frequencies, all_twists, scores, lengths, strict=True
        ):
            # at least the grid point nearest to the consensus
            difference = (frequency / consensus - 1).abs()
            near = difference <= max(repeat_tolerance, float(difference.min()))
            score = score * near[:, None]
            best = int(score.argmax())
            repeats.append(1 / frequency[best // len(twist)])
            twists.append(twist[best % len(twist)])
            total += float(score.max()) * n
        candidates[total] = Lattice(
            torch.stack(repeats).to(values.device),
            torch.stack(twists).to(values.device),
            hand,
            n_protofilaments,
            n_starts,
        )
    return candidates[max(candidates)]
