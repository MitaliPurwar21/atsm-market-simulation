"""Zoo agents: market maker, momentum, mean reversion, manipulator, noise, institutional.

Importing this package triggers @register_agent decorators for all zoo agents.
"""

from atsm.agents.zoo import (
    institutional,  # noqa: F401
    manipulator,  # noqa: F401
    market_maker,  # noqa: F401
    mean_reversion,  # noqa: F401
    momentum,  # noqa: F401
    noise,  # noqa: F401
)
