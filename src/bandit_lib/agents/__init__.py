"""Agent package — classical, periodic-offline, clustering, and neural agents."""

from .adapter import AgentAdapter
from .classical import (
    EpsilonGreedyAgent,
    GreedyGlobalAgent,
    GreedyInputAgent,
    LinUCBAgent,
    LinUCBGlobalAgent,
    LinUCBIndAgent,
    ThompsonSamplingAgent,
    UCB1Agent,
)
from .clustering import (
    CLUBAgent,
    COFIBAAgent,
    LCCLUBLAgent,
    LCCLUBLPairwiseAgent,
    LCCLUBUAgent,
    LOCBAgent,
    OracleClusterAgent,
    PhaseLCCLUBLAgent,
    SCLUBAgent,
    SCLUBFastAgent,
    UniCornAgent,
    UniSCornAgent,
)
from .linear_batch import (
    BATCH_CHUNK_SIZE,
    context_chunks,
    dense_feature_batch,
    disjoint_ucb_actions,
    grouped_ucb_actions,
    posterior_after_batch,
    rowwise_ucb_actions,
    selected_feature_batch,
    shared_ucb_actions,
    single_disjoint_ucb_action,
    single_ucb_action,
)
from .neural import (
    CNNEpsilonAgent,
    CNNTSAgent,
    CNNUCBAgent,
    EENetAgent,
    NeuralEpsilonAgent,
    NeuralTSAgent,
    NeuralUCBAgent,
    NeuralUCBIndAgent,
)
from .periodic_offline import PeriodicOfflineRouteAgent
from .presets import RELEASED_PRESETS

AGENT_TABLE = {
    # Classical
    "linucb": LinUCBAgent,
    "linucb_global": LinUCBGlobalAgent,
    "linucb_ind": LinUCBIndAgent,
    "linucb_input": LinUCBIndAgent,
    "greedy_global": GreedyGlobalAgent,
    "greedy_input": GreedyInputAgent,
    "ucb1": UCB1Agent,
    "egreedy": EpsilonGreedyAgent,
    "thompson": ThompsonSamplingAgent,
    # Offline-style periodic refit
    "periodic_offline": PeriodicOfflineRouteAgent,
    # Clustering
    "club": CLUBAgent,
    "lc_club_l": LCCLUBLAgent,
    "lc_club_l_pw": LCCLUBLPairwiseAgent,
    "lc_club_u": LCCLUBUAgent,
    "phase_lc_club_l": PhaseLCCLUBLAgent,
    "sclub": SCLUBAgent,
    "sclub_fast": SCLUBFastAgent,
    "cofiba": COFIBAAgent,
    "unicorn": UniCornAgent,
    "uniscorn": UniSCornAgent,
    "locb": LOCBAgent,
    "oracle": OracleClusterAgent,
    "oracle_cluster": OracleClusterAgent,
    # Neural
    "neural_ucb": NeuralUCBAgent,
    "neural_ucb_ind": NeuralUCBIndAgent,
    "eenet": EENetAgent,
    "neural_ts": NeuralTSAgent,
    "neural_epsilon": NeuralEpsilonAgent,
    "cnn_ucb": CNNUCBAgent,
    "cnn_ts": CNNTSAgent,
    "cnn_epsilon": CNNEpsilonAgent,
    # Released-code presets of the clustering baselines (see agents/presets.py)
    **RELEASED_PRESETS,
}
