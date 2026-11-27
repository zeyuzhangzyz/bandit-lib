"""Self-contained agent implementations (no external dependencies)."""

from .base_agent import LegacyBanditAgent
from .club_agent import CLUBAgent
from .cnn_epsilon_agent import CNNEpsilonAgent
from .cnn_ts_agent import CNNTSAgent
from .cnn_ucb_agent import CNNUCBAgent
from .cofiba_agent import COFIBAAgent
from .eenet_agent import EENetAgent
from .egreedy_agent import EpsilonGreedyAgent
from .linucb_agent import LinUCBAgent
from .locb_agent import LOCBAgent
from .neural_epsilon_agent import NeuralEpsilonAgent
from .neural_ts_agent import NeuralTSAgent
from .neural_ucb_agent import NeuralUCBAgent
from .sclub_agent import SCLUBAgent
from .thompson_agent import ThompsonSamplingAgent
from .ucb1_agent import UCB1Agent
from .unicorn_agent import UniCornAgent
from .uniscorn_agent import UniSCornAgent

__all__ = [
    "LegacyBanditAgent",
    "LinUCBAgent",
    "UCB1Agent",
    "EpsilonGreedyAgent",
    "ThompsonSamplingAgent",
    "CLUBAgent",
    "SCLUBAgent",
    "COFIBAAgent",
    "UniCornAgent",
    "UniSCornAgent",
    "LOCBAgent",
    "NeuralUCBAgent",
    "EENetAgent",
    "NeuralTSAgent",
    "NeuralEpsilonAgent",
    "CNNUCBAgent",
    "CNNTSAgent",
    "CNNEpsilonAgent",
]
