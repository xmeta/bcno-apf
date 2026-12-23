"""Sparse instrument touchweight observations, without imputation."""
from dataclasses import dataclass
from types import MappingProxyType
from key_mechanics import touchweight_components


@dataclass(frozen=True)
class Touchweight:
    pitch: int
    down_g: float
    up_g: float

    def __post_init__(self):
        if type(self.pitch) is not int or not 21 <= self.pitch <= 108:
            raise ValueError("pitch outside standard 88-key range")
        touchweight_components(self.down_g, self.up_g)

    def forces(self):
        return touchweight_components(self.down_g, self.up_g)


def touchweight_profile(observations):
    """Immutable pitch lookup; absent observations remain absent."""
    result = {}
    for observation in observations:
        if type(observation) is not Touchweight:
            raise ValueError("expected Touchweight observation")
        if observation.pitch in result:
            raise ValueError("duplicate pitch")
        result[observation.pitch] = observation
    return MappingProxyType(result)
