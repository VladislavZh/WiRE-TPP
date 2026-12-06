"""The intensity networks of the paper and their construction from a seed."""

from __future__ import annotations

from wire_tpp.networks.base import IntensityNetwork
from wire_tpp.networks.cotic import CoticConfig, CoticNetwork
from wire_tpp.networks.quadrature import CompensatorQuadrature
from wire_tpp.networks.transformer import RoTHPConfig, RoTHPNetwork
from wire_tpp.seeds import stream_seed

BACKBONES = ("cotic", "rothp")
PROTOTYPE_NOISE = 0.02


def create_network(
    backbone: str, n_marks: int, quadrature: CompensatorQuadrature, seed: int
) -> IntensityNetwork:
    """An untrained network with one output per event type."""
    initialization = stream_seed(seed, "network")
    if backbone == "cotic":
        return CoticNetwork(n_marks, CoticConfig(), quadrature, initialization)
    if backbone == "rothp":
        return RoTHPNetwork(n_marks, RoTHPConfig(), quadrature, initialization)
    raise ValueError(f"unknown backbone: {backbone}")


def create_prototype_network(
    backbone: str, n_marks: int, prototypes: int, quadrature: CompensatorQuadrature, seed: int
) -> IntensityNetwork:
    """The same network with its output layer resized to `prototypes` shared scalar outputs.

    With prototypes = n_marks the network has exactly the size of the one without clusters.
    """
    network = create_network(backbone, n_marks, quadrature, seed)
    network.resize_outputs(prototypes, PROTOTYPE_NOISE, stream_seed(seed, "prototypes"))
    return network
