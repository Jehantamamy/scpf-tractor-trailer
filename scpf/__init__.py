"""SCPF: stateful circular potential field for tractor-trailer navigation."""
from .config import Params
from .planners import APFPlanner, CPFPlanner, CBFQPPlanner, ArtDWAPlanner, SCPFPlanner
from .simulator import run_episode

PLANNERS = {
    "APF": APFPlanner,
    "CPF": CPFPlanner,
    "CBF-QP": CBFQPPlanner,
    "Art-DWA": ArtDWAPlanner,
    "SCPF": SCPFPlanner,
}

__all__ = [
    "Params",
    "APFPlanner",
    "CPFPlanner",
    "CBFQPPlanner",
    "ArtDWAPlanner",
    "SCPFPlanner",
    "run_episode",
    "PLANNERS",
]
