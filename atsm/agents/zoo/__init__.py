"""Zoo agents: market maker, momentum, mean reversion, manipulator, noise, institutional.

Importing this package triggers @register_agent decorators for all zoo agents.
"""

from atsm.agents.zoo import institutional  # noqa: F401
from atsm.agents.zoo import manipulator  # noqa: F401
from atsm.agents.zoo import market_maker  # noqa: F401
from atsm.agents.zoo import mean_reversion  # noqa: F401
from atsm.agents.zoo import momentum  # noqa: F401
from atsm.agents.zoo import noise  # noqa: F401
