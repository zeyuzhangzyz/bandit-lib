"""Neural bandit agents."""

from typing import Any

from ..agents.adapter import AgentAdapter
from ..agents.params import ParamSpec

_REF_SCHEDULE = "The reference code retrains every 10 rounds for t < {n}, then every 100."


class NeuralUCBAgent(AgentAdapter):
    """NeuralUCB (diagonal), following ``neuralUCB.py`` of the CNN-UCB repository.

    Width ``sqrt(sum(lam * nu * g**2 / U))`` with ``U`` initialised to
    ``lam * I``; no weight decay.  Retrains after every update (the inner
    default ``train_every=1``; pass ``train_every`` to change it).  The
    reference script retrains every 10 rounds for t < 2000, then every 100.
    """

    PARAMS = (
        ParamSpec("hidden", 64, int, "Hidden width."),
        ParamSpec("lr", 0.01, float, "Learning rate."),
        ParamSpec("nu", 0.01, float, "Confidence scaling nu (width uses lam * nu * g^2 / U)."),
        ParamSpec("lam", 0.1, float, "Regularization lam: initial U = lam * I; also scales the width."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.neural_ucb_agent import NeuralUCBAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class NeuralUCBIndAgent(AgentAdapter):
    """NeuralUCB-ind: per-user independent NeuralUCB."""

    PARAMS = (
        ParamSpec("n_users", 0, int, "Number of users (0 = grow on demand)."),
        ParamSpec("hidden", 64, int, "Hidden width."),
        ParamSpec("lr", 0.01, float, "Learning rate."),
        ParamSpec("nu", 0.01, float, "Confidence scaling nu (width uses lam * nu * g^2 / U)."),
        ParamSpec("lam", 0.1, float, "Regularization lam: initial U = lam * I; also scales the width."),
        ParamSpec("train_every", 10, int, "Retrain a user's network after every train_every-th update of that user."),
        ParamSpec("train_iters_cap", 200, int, "Cap on SGD iterations per retrain."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.neural_ucb_ind_agent import NeuralUCBIndAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class EENetAgent(AgentAdapter):
    """EE-Net."""

    PARAMS = (
        ParamSpec("hidden", 100, int, "Hidden width."),
        ParamSpec("pool_step_size", 50, int, "Pool update interval."),
        ParamSpec("lr_exploit", 0.01, float, "Exploit network learning rate."),
        ParamSpec("lr_explore", 0.001, float, "Explore network learning rate."),
        ParamSpec("lr_decision", 0.01, float, "Decision model learning rate."),
        ParamSpec("neural_decision_maker", False, bool, "Use neural decision module."),
        ParamSpec("train_every", 10, int, "Retrain after every train_every-th update (fixed interval). "
                  + _REF_SCHEDULE.format(n=1000)),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.eenet_agent import EENetAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class NeuralTSAgent(AgentAdapter):
    """Neural Thompson Sampling."""

    PARAMS = (
        ParamSpec("hidden", 100, int, "Hidden width."),
        ParamSpec("nu", 0.1, float, "Posterior scaling."),
        ParamSpec("lr", 1e-4, float, "Learning rate."),
        ParamSpec("train_every", 10, int, "Retrain after every train_every-th update (fixed interval). "
                  + _REF_SCHEDULE.format(n=2000)),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.neural_ts_agent import NeuralTSAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class NeuralEpsilonAgent(AgentAdapter):
    """Neural epsilon-greedy."""

    PARAMS = (
        ParamSpec("hidden", 100, int, "Hidden width."),
        ParamSpec("p", 0.1, float, "Exploration probability."),
        ParamSpec("lr", 1e-3, float, "Learning rate."),
        ParamSpec("train_every", 10, int, "Retrain after every train_every-th update (fixed interval). "
                  + _REF_SCHEDULE.format(n=2000)),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.neural_epsilon_agent import NeuralEpsilonAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class CNNUCBAgent(AgentAdapter):
    """CNN-UCB."""

    PARAMS = (
        ParamSpec("hidden", 100, int, "Flattened size before fc1; for the 2D backbone 64 * (H // 4) * (W // 4) (31360 for 28x28 MNIST)."),
        ParamSpec("in_channel", 1, int, "Input channels."),
        ParamSpec("lam", 1e-5, float, "Regularization lam: initial U = lam * I; also scales the width."),
        ParamSpec("nu", 0.01, float, "Confidence scaling nu (width uses lam * nu * g^2 / U)."),
        ParamSpec("if_2d", True, bool, "Use the 2D CNN backbone."),
        ParamSpec("kernel_s", 2, int, "Kernel size for 1D CNN mode."),
        ParamSpec("lr", 0.001, float, "Learning rate."),
        ParamSpec("train_every", 10, int, "Retrain after every train_every-th update (fixed interval). "
                  + _REF_SCHEDULE.format(n=1000)),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.cnn_ucb_agent import CNNUCBAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class CNNTSAgent(AgentAdapter):
    """CNN-TS."""

    PARAMS = (
        ParamSpec("hidden", 100, int, "Flattened size before fc1; for the 2D backbone 64 * (H // 4) * (W // 4) (31360 for 28x28 MNIST)."),
        ParamSpec("in_channel", 1, int, "Input channels."),
        ParamSpec("nu", 0.001, float, "Posterior scaling."),
        ParamSpec("m", 100, int, "Width m in the gradient scaling g / sqrt(m) of the design (reference: 100)."),
        ParamSpec("if_2d", True, bool, "Use the 2D CNN backbone."),
        ParamSpec("kernel_s", 2, int, "Kernel size for 1D CNN mode."),
        ParamSpec("lr", 0.001, float, "Learning rate."),
        ParamSpec("train_every", 10, int, "Retrain after every train_every-th update (fixed interval). "
                  + _REF_SCHEDULE.format(n=1000)),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.cnn_ts_agent import CNNTSAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class CNNEpsilonAgent(AgentAdapter):
    """CNN epsilon-greedy."""

    PARAMS = (
        ParamSpec("hidden", 100, int, "Flattened size before fc1; for the 2D backbone 64 * (H // 4) * (W // 4) (31360 for 28x28 MNIST)."),
        ParamSpec("in_channel", 1, int, "Input channels."),
        ParamSpec("p", 0.1, float, "Exploration probability."),
        ParamSpec("if_2d", True, bool, "Use the 2D CNN backbone."),
        ParamSpec("kernel_s", 2, int, "Kernel size for 1D CNN mode."),
        ParamSpec("lr", 0.001, float, "Learning rate."),
        ParamSpec("train_every", 10, int, "Retrain after every train_every-th update (fixed interval). "
                  + _REF_SCHEDULE.format(n=1000)),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.cnn_epsilon_agent import CNNEpsilonAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)
