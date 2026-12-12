"""Reproducible train and held-out splits in dimensionless capability space."""

from dataclasses import dataclass, fields

import numpy as np

from .dynamics import DriveParameters


@dataclass(frozen=True)
class Capability:
    length: float
    speed: float
    turn: float
    acceleration: float
    braking: float
    angular_acceleration: float
    linear_lag: float
    angular_lag: float
    aspect: float

    def drive_parameters(self):
        time = self.length / self.speed
        omega = self.turn / time
        return DriveParameters(
            self.length, self.speed, omega, self.acceleration * self.speed / time,
            self.braking * self.speed / time, self.angular_acceleration * omega / time,
            self.linear_lag * time, self.angular_lag * time,
        )


# Same numerical support for all splits. Only the combinations below are held out.
RANGES = {
    "length": (0.38, 0.85),
    "speed": (0.55, 1.15),
    "turn": (0.85, 1.65),
    "acceleration": (0.85, 1.6),
    "braking": (0.65, 1.75),
    "angular_acceleration": (1.5, 3.3),
    "linear_lag": (0.12, 0.40),
    "angular_lag": (0.08, 0.25),
    "aspect": (0.28, 0.62),
}

# Extended dimensionless hypercube spanning fast Jackal rovers (Pi_turn=0.33), IR-SIM rovers, and 6 mm microrobots.
UNIVERSAL_RANGES = {
    "length": (0.38, 0.85),
    "speed": (0.55, 1.15),
    "turn": (0.30, 3.60),
    "acceleration": (0.85, 4.20),
    "braking": (0.65, 4.20),
    "angular_acceleration": (1.50, 7.50),
    "linear_lag": (0.02, 0.45),
    "angular_lag": (0.02, 0.40),
    "aspect": (0.25, 1.00),
}
_LOW = (0.0, 0.30)
_HIGH = (0.70, 1.0)
HOLDOUTS = {
    "large_fast_weak_brake_long_lag": {
        "length": _HIGH, "speed": _HIGH, "braking": _LOW, "linear_lag": _HIGH,
    },
    "slender_low_turn": {"aspect": _LOW, "turn": _LOW},
    "small_fast_long_lag": {"length": _LOW, "speed": _HIGH, "linear_lag": _HIGH},
}


def _fraction(value, name):
    low, high = RANGES[name]
    return (value - low) / (high - low)


def held_out_regions(capability):
    return tuple(
        name for name, bounds in HOLDOUTS.items()
        if all(low - 1e-12 <= _fraction(getattr(capability, group), group) <= high + 1e-12
               for group, (low, high) in bounds.items())
    )


def sample_capability(rng: np.random.Generator, split="train") -> Capability:
    if split not in ("train", *HOLDOUTS):
        raise ValueError(f"Unknown capability split: {split}")
    bounds = HOLDOUTS.get(split, {})
    desired = () if split == "train" else (split,)
    while True:
        values = {}
        for field in fields(Capability):
            name = field.name
            low, high = RANGES[name]
            fraction = rng.uniform(*bounds.get(name, (0, 1)))
            values[name] = low + (high - low) * fraction
        candidate = Capability(**values)
        if held_out_regions(candidate) == desired:
            return candidate


def sample_universal_capability(rng: np.random.Generator) -> Capability:
    """Sample uniformly across the extended cross-scale dimensionless capability space."""
    return Capability(**{
        field.name: float(rng.uniform(*UNIVERSAL_RANGES[field.name]))
        for field in fields(Capability)
    })
