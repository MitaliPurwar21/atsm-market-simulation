"""MultiAssetMarketEnv — Gymnasium environment for student training.

Manages 5 independent order books coordinated by correlated GBM prices,
a zoo of background agents, and the student's portfolio. Follows the
standard Gymnasium Env interface.

Key design:
- 3 separate RNG streams (env, price, agent) for reproducibility
- Portfolio initialized in reset() with cash and zero positions
- Observation: 769-dim (5 x 148 per-asset + 25 global + 4 opponent)
- Action: 6-dim portfolio weights (5 stocks + cash)
- Reward: DSR + turnover penalty + drawdown penalty

Data flow per step (PLAN Part 2, lines 116-124):
    1. Generate correlated fundamental price shocks
    2. Check for regime transitions
    3. Apply any scheduled shocks
    4. All zoo agents: observe() -> act() -> submit orders (shuffled)
    5. Student action: weights -> limit orders
    6. All order books: match pending orders
    7. Compute student reward
    8. Build next observation

Source: PLAN Part 7, lines 653-660
"""

from __future__ import annotations

import logging
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from atsm.agents.zoo.manipulator import ManipulatorAgent
from atsm.agents.zoo.market_maker import MarketMakerAgent
from atsm.core.constants import (
    DRAWDOWN_PENALTY_LAMBDA,
    DRAWDOWN_THRESHOLD,
    DSR_A0,
    DSR_B0,
    DSR_DENOMINATOR_CLAMP,
    DSR_ETA,
    MIN_TRADE_FRACTION,
    OPPONENT_ROLLING_WINDOW,
    STUDENT_MAX_SLIPPAGE,
    TURNOVER_PENALTY_LAMBDA,
)
from atsm.core.registry import create_population, ensure_market_makers
from atsm.core.types import (
    AgentConfig,
    MarketConfig,
    Order,
    OrderSide,
    OrderType,
    Trade,
)
from atsm.envs.orderbook import OrderBook
from atsm.envs.price_process import FundamentalPriceProcess

logger = logging.getLogger(__name__)


class MultiAssetMarketEnv(gym.Env):
    """Multi-asset market environment for training the student agent.

    Coordinates 5 independent order books with correlated GBM price dynamics,
    a heterogeneous zoo of background agents, and the student's portfolio.

    Observation space: Box(shape=(769,))
        5 x 148 per-asset features + 25 global features + 4 opponent features

    Action space: Box(shape=(6,))
        Portfolio weights for 5 stocks + cash

    Attributes:
        config: Market configuration.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        config: MarketConfig,
        agent_configs: list[AgentConfig] | None = None,
        seed: int = 42,
        trained_zoo_networks: dict | None = None,
    ) -> None:
        """Initialize the multi-asset market environment.

        Args:
            config: Market configuration (prices, drifts, volatilities, etc.).
            agent_configs: Zoo agent configurations. If None, no zoo agents.
            seed: Base random seed for all RNG streams.
            trained_zoo_networks: Optional dict mapping AgentType to trained
                ZooRLNetwork. If provided and rl_enabled=True, RL zoo agents
                are created instead of rule-based ones.
        """
        super().__init__()
        self.config = config
        self._agent_configs = ensure_market_makers(
            agent_configs or [], config.num_assets
        )
        self._base_seed = seed
        self._trained_zoo_networks = trained_zoo_networks

        # Observation and action spaces
        # Source: PLAN Part 5, lines 388, 418-430; Part 7, line 654-655
        num_assets = config.num_assets
        obs_dim = num_assets * 148 + 25 + 4  # 769 for 5 assets
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(num_assets + 1,), dtype=np.float64
        )

        # 3 separate RNG streams for reproducibility
        # Source: PLAN Part 7, lines 659-660
        ss = np.random.SeedSequence(seed)
        env_seed, price_seed, agent_seed = ss.spawn(3)
        self._env_rng = np.random.default_rng(env_seed)
        self._price_rng = np.random.default_rng(price_seed)
        self._agent_rng = np.random.default_rng(agent_seed)

        # Order books (one per asset)
        self._order_books: list[OrderBook] = [
            OrderBook(
                asset_id=i,
                tick_size=config.tick_size,
                fee_rate=config.fee_rate,
            )
            for i in range(num_assets)
        ]

        # Price process
        self._price_process = FundamentalPriceProcess(
            config=config, rng=self._price_rng
        )

        # Student portfolio state (must be set before create_population)
        self._num_assets = num_assets

        # Zoo agents (created fresh on reset)
        self._zoo_agents = create_population(
            self._agent_configs, base_seed=seed + 1000,
            num_assets=self._num_assets,
            trained_networks=self._trained_zoo_networks,
        )
        self._cash: float = 0.0
        self._positions: NDArray[np.float64] = np.zeros(num_assets, dtype=np.float64)
        self._portfolio_value: float = 0.0
        self._prev_portfolio_value: float = 0.0
        self._prev_weights: NDArray[np.float64] = np.zeros(
            num_assets + 1, dtype=np.float64
        )
        self._peak_portfolio_value: float = 0.0

        # DSR tracking (Moody & Saffell 2001)
        # Source: PLAN Part 5, lines 463-472
        self._dsr_A: float = DSR_A0
        self._dsr_B: float = DSR_B0

        # History buffers for observation building
        self._price_history: NDArray[np.float64] = np.zeros(
            (50, num_assets), dtype=np.float64
        )
        self._volume_history: NDArray[np.float64] = np.zeros(
            (50, num_assets), dtype=np.float64
        )
        self._return_history: NDArray[np.float64] = np.zeros(
            (28, num_assets), dtype=np.float64
        )

        # Opponent modeling buffers
        self._order_flow_history: NDArray[np.float64] = np.zeros(
            OPPONENT_ROLLING_WINDOW, dtype=np.float64
        )
        self._cancel_rate_history: NDArray[np.float64] = np.zeros(
            OPPONENT_ROLLING_WINDOW, dtype=np.float64
        )
        self._spread_history: NDArray[np.float64] = np.zeros(
            OPPONENT_ROLLING_WINDOW, dtype=np.float64
        )

        # Step counter
        self._step_count: int = 0
        self._student_agent_id: int = 9999  # reserved ID for student

        # Order ID counter and outstanding order tracking for student
        self._next_student_order_id: int = 100_000
        self._outstanding_student_orders: list[int] = []

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Reset environment to initial state.

        Initializes portfolio with cash and zero positions. Seeds order books
        with initial liquidity. Resets price process and zoo agents.

        Args:
            seed: Optional seed override.
            options: Optional reset options.

        Returns:
            Tuple of (observation, info).

        Source: PLAN Part 7, line 658
        """
        super().reset(seed=seed)

        if seed is not None:
            ss = np.random.SeedSequence(seed)
            env_seed, price_seed, agent_seed = ss.spawn(3)
            self._env_rng = np.random.default_rng(env_seed)
            self._price_rng = np.random.default_rng(price_seed)
            self._agent_rng = np.random.default_rng(agent_seed)

        # Reset price process
        self._price_process = FundamentalPriceProcess(
            config=self.config, rng=self._price_rng
        )

        # Reset order books with initial fundamental prices
        prices = self._price_process.get_prices()
        for i, book in enumerate(self._order_books):
            book.reset(fundamental_price=prices[i])

        # Reset zoo agents
        self._zoo_agents = create_population(
            self._agent_configs, base_seed=self._base_seed + 1000,
            num_assets=self._num_assets,
            trained_networks=self._trained_zoo_networks,
        )
        for agent in self._zoo_agents:
            agent.reset()

        # Initialize student portfolio
        self._cash = self.config.initial_cash
        self._positions = np.zeros(self._num_assets, dtype=np.float64)
        self._portfolio_value = self._cash
        self._prev_portfolio_value = self._cash
        self._peak_portfolio_value = self._cash
        self._prev_weights = np.zeros(self._num_assets + 1, dtype=np.float64)
        self._prev_weights[-1] = 1.0  # start fully in cash

        # Reset DSR tracking
        self._dsr_A = DSR_A0
        self._dsr_B = DSR_B0

        # Reset history buffers
        self._price_history = np.zeros((50, self._num_assets), dtype=np.float64)
        self._volume_history = np.zeros((50, self._num_assets), dtype=np.float64)
        self._return_history = np.zeros((28, self._num_assets), dtype=np.float64)
        self._order_flow_history = np.zeros(OPPONENT_ROLLING_WINDOW, dtype=np.float64)
        self._cancel_rate_history = np.zeros(OPPONENT_ROLLING_WINDOW, dtype=np.float64)
        self._spread_history = np.zeros(OPPONENT_ROLLING_WINDOW, dtype=np.float64)

        # Fill initial price history with fundamental price
        for i in range(50):
            self._price_history[i] = prices

        self._step_count = 0
        self._next_student_order_id = 100_000
        self._outstanding_student_orders.clear()

        obs = self._build_observation()
        info = self._build_info([])

        return obs, info

    def step(
        self, action: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        """Execute one timestep.

        Data flow (PLAN Part 2, lines 116-124):
            1-3. Price process step (GBM + regime + shocks)
            4.   Zoo agents observe, cancel, act (shuffled order)
            5.   Student weights -> limit orders
            6.   Order books match all pending orders
            7.   Compute reward
            8.   Build observation

        Args:
            action: Portfolio weights, shape (num_assets + 1,).

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        self._step_count += 1

        # --- Steps 1-3: Price process (regime transition, shocks, GBM) ---
        new_prices = self._price_process.step()

        # Set timestamps on all order books
        for book in self._order_books:
            book.set_timestamp(self._step_count)

        # Cancel stale student orders from previous step BEFORE zoo agents act
        for oid in self._outstanding_student_orders:
            for book in self._order_books:
                book.cancel_order(oid)
        self._outstanding_student_orders.clear()

        # --- Step 4: Zoo agents observe, cancel, act (shuffled order) ---
        all_trades: list[Trade] = []

        # Shuffle zoo agent order with deterministic seed
        # Source: PLAN Part 3, line 160
        agent_indices = list(range(len(self._zoo_agents)))
        self._agent_rng.shuffle(agent_indices)
        # Market makers react last. Otherwise their new quotes are used up by
        # orders that other agents are about to cancel.
        agent_indices.sort(
            key=lambda i: isinstance(self._zoo_agents[i], MarketMakerAgent)
        )

        for idx in agent_indices:
            agent = self._zoo_agents[idx]

            # Build per-asset observation for this agent's traded asset
            agent_asset_id = getattr(agent, "asset_id", 0)
            zoo_obs_for_agent = self._build_zoo_observation(agent_asset_id, agent=agent)
            agent.observe(zoo_obs_for_agent)
            if isinstance(agent, (MarketMakerAgent, ManipulatorAgent)):
                agent.set_reference_price(float(new_prices[agent_asset_id]))

            # Cancel orders first
            cancel_ids = agent.cancel_orders()
            for cancel_id in cancel_ids:
                for book in self._order_books:
                    book.cancel_order(cancel_id)

            # Agent acts
            orders = agent.act()
            for order in orders:
                if 0 <= order.asset_id < self._num_assets:
                    trades = self._order_books[order.asset_id].submit_order(order)
                    all_trades.extend(trades)
                    self._record_agent_fills(trades)

        # --- Step 5: Student action -> limit orders ---
        student_trades = self._execute_student_action(action, new_prices)
        all_trades.extend(student_trades)
        self._record_agent_fills(student_trades)

        # --- Step 6: Update portfolio value ---
        mid_prices = self._get_mid_prices(new_prices)
        self._prev_portfolio_value = self._portfolio_value
        self._portfolio_value = self._cash + float(np.sum(self._positions * mid_prices))
        self._peak_portfolio_value = max(
            self._peak_portfolio_value, self._portfolio_value
        )

        # --- Step 7: Compute reward ---
        current_weights = self._compute_current_weights(mid_prices)
        reward = self._compute_reward(current_weights)
        self._prev_weights = current_weights

        # --- Step 8: Update history and build observation ---
        # Use market mid prices for history (aligns with valuation & execution).
        mid_prices = self._get_mid_prices(new_prices)
        self._update_histories(mid_prices, all_trades)
        obs = self._build_observation()

        # Episode termination
        # Bankruptcy: portfolio drops below 10% of initial cash
        bankruptcy_threshold = self.config.initial_cash * 0.10
        terminated = self._portfolio_value < bankruptcy_threshold
        truncated = (not terminated) and self._step_count >= self.config.episode_length

        info = self._build_info(all_trades)

        # Update zoo agents with reward signal
        for agent in self._zoo_agents:
            agent.update(reward=0.0, done=terminated or truncated)

        return obs, reward, terminated, truncated, info

    def _record_agent_fills(self, trades: list[Trade]) -> None:
        """Update the inventory of both sides of each trade.

        Resting orders are filled while another agent acts, so the owner of the
        resting order has to be informed as well as the agent that submitted.
        """
        agents = {a.agent_id: a for a in self._zoo_agents}
        for trade in trades:
            buyer = agents.get(trade.buyer_agent_id)
            seller = agents.get(trade.seller_agent_id)
            if buyer is not None:
                buyer.inventory += trade.quantity
            if seller is not None:
                seller.inventory -= trade.quantity

    def close(self) -> None:
        """Clean up resources."""
        pass

    # -----------------------------------------------------------------------
    # Student Action Execution
    # -----------------------------------------------------------------------

    def _project_weights(self, raw_weights: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project raw action weights onto the feasible portfolio simplex.

        Delegates to the canonical implementation in constraints.py which
        handles all edge cases including target_sum < 0.

        Source: PLAN Part 5, lines 432-449

        Args:
            raw_weights: Unconstrained weights, shape (num_assets + 1,).

        Returns:
            Projected weights, shape (num_assets + 1,), summing to 1.0.
        """
        from atsm.agents.student.constraints import project_weights

        return project_weights(raw_weights, num_assets=self._num_assets)

    def _execute_student_action(
        self, weights: NDArray[np.float64], prices: NDArray[np.float64]
    ) -> list[Trade]:
        """Translate portfolio weights into limit orders and submit them.

        Source: PLAN Part 5, lines 451-458

        Args:
            weights: Raw portfolio weights, shape (num_assets + 1,).
            prices: Current fundamental prices.

        Returns:
            List of trades from student order execution.
        """
        # Project weights to enforce all portfolio constraints
        weights = self._project_weights(weights)

        mid_prices = self._get_mid_prices(prices)
        portfolio_value = self._cash + float(np.sum(self._positions * mid_prices))
        min_trade_value = portfolio_value * MIN_TRADE_FRACTION

        trades: list[Trade] = []
        for i in range(self._num_assets):
            target_value = weights[i] * portfolio_value
            current_value = self._positions[i] * mid_prices[i]
            delta = target_value - current_value

            if abs(delta) < min_trade_value:
                continue

            if mid_prices[i] <= 0:
                continue

            quantity = abs(delta) / mid_prices[i]

            # The limit lies beyond the best quote, so the order is filled at
            # once and pays the spread. An order close to the mid price would
            # only be filled when somebody else misprices an order.
            if delta > 0:
                price = mid_prices[i] * (1.0 + STUDENT_MAX_SLIPPAGE)
                side = OrderSide.BUY
            else:
                price = mid_prices[i] * (1.0 - STUDENT_MAX_SLIPPAGE)
                side = OrderSide.SELL

            order = Order(
                order_id=self._next_student_order_id,
                agent_id=self._student_agent_id,
                asset_id=i,
                order_type=OrderType.LIMIT,
                side=side,
                price=price,
                quantity=quantity,
                timestamp=self._step_count,
            )
            self._next_student_order_id += 1
            self._outstanding_student_orders.append(order.order_id)

            order_trades = self._order_books[i].submit_order(order)
            for trade in order_trades:
                self._apply_trade_to_portfolio(trade, i)
            trades.extend(order_trades)

        return trades

    def _apply_trade_to_portfolio(self, trade: Trade, asset_id: int) -> None:
        """Update student's cash and positions from a trade.

        Args:
            trade: The executed trade.
            asset_id: Asset index.
        """
        if trade.buyer_agent_id == self._student_agent_id:
            # Student bought
            self._positions[asset_id] += trade.quantity
            self._cash -= trade.price * trade.quantity + trade.fee
        elif trade.seller_agent_id == self._student_agent_id:
            # Student sold — clamp to owned shares to prevent short selling
            sell_qty = min(trade.quantity, max(0.0, self._positions[asset_id]))
            if sell_qty > 0:
                # Prorate fee to actual shares sold
                fee_fraction = sell_qty / trade.quantity if trade.quantity > 0 else 1.0
                self._positions[asset_id] = max(
                    0.0, self._positions[asset_id] - sell_qty
                )
                self._cash += trade.price * sell_qty - trade.fee * fee_fraction

    # -----------------------------------------------------------------------
    # Reward Computation
    # -----------------------------------------------------------------------

    def _compute_reward(self, current_weights: NDArray[np.float64]) -> float:
        """Compute student reward: DSR - turnover penalty - drawdown penalty.

        Source: PLAN Part 5, lines 460-485

        Args:
            current_weights: Current portfolio weights.

        Returns:
            Scalar reward.
        """
        # Per-step return
        if self._prev_portfolio_value > 0:
            R_t = (
                self._portfolio_value - self._prev_portfolio_value
            ) / self._prev_portfolio_value
        else:
            R_t = 0.0

        # DSR (Moody & Saffell 2001)
        # Source: PLAN Part 5, lines 466-472
        A_prev = self._dsr_A
        B_prev = self._dsr_B

        self._dsr_A = A_prev + DSR_ETA * (R_t - A_prev)
        self._dsr_B = B_prev + DSR_ETA * (R_t**2 - B_prev)

        denominator = B_prev - A_prev**2
        if denominator <= DSR_DENOMINATOR_CLAMP:
            dsr = 0.0
        else:
            dsr = (B_prev * (R_t - A_prev) - 0.5 * A_prev * (R_t**2 - B_prev)) / (
                denominator**1.5
            )

        # Turnover penalty: L1 norm of weight changes
        # Source: PLAN Part 5, lines 475-477
        turnover = float(np.sum(np.abs(current_weights - self._prev_weights)))

        # Drawdown penalty: quadratic beyond threshold
        # Source: PLAN Part 5, lines 479-484
        if self._peak_portfolio_value > 0:
            drawdown = (
                self._peak_portfolio_value - self._portfolio_value
            ) / self._peak_portfolio_value
        else:
            drawdown = 0.0

        drawdown_penalty = max(0.0, drawdown - DRAWDOWN_THRESHOLD) ** 2

        reward = (
            dsr
            - TURNOVER_PENALTY_LAMBDA * turnover
            - DRAWDOWN_PENALTY_LAMBDA * drawdown_penalty
        )

        return reward

    # -----------------------------------------------------------------------
    # Observation Building
    # -----------------------------------------------------------------------

    def _build_observation(self) -> NDArray[np.float64]:
        """Build the 769-dim student observation vector.

        Layout: 5 x 148 per-asset + 25 global + 4 opponent

        Source: PLAN Part 5, lines 418-430

        Returns:
            Observation array of shape (769,).
        """
        obs_parts: list[NDArray[np.float64]] = []

        # Per-asset features (148 each)
        for i in range(self._num_assets):
            asset_obs = self._build_per_asset_observation(i)
            obs_parts.append(asset_obs)

        # Global features (25)
        global_obs = self._build_global_observation()
        obs_parts.append(global_obs)

        # Opponent features (4)
        opponent_obs = self._build_opponent_observation()
        obs_parts.append(opponent_obs)

        return np.concatenate(obs_parts)

    def _build_per_asset_observation(self, asset_id: int) -> NDArray[np.float64]:
        """Build 148-dim observation for one asset.

        Layout: L2 book (20) + price history (50) + volume history (50) + returns (28)

        Args:
            asset_id: Asset index.

        Returns:
            Array of shape (148,).
        """
        # L2 orderbook snapshot: 20 values
        # 5 bid (price, qty) + 5 ask (price, qty) = 20
        snapshot = self._order_books[asset_id].get_l2_snapshot(depth=5)
        l2 = np.zeros(20, dtype=np.float64)
        for j, (price, qty) in enumerate(snapshot["bids"][:5]):
            l2[j * 2] = price
            l2[j * 2 + 1] = qty
        for j, (price, qty) in enumerate(snapshot["asks"][:5]):
            l2[10 + j * 2] = price
            l2[10 + j * 2 + 1] = qty

        # Price history: last 50 mid-prices
        price_hist = self._price_history[:, asset_id].copy()

        # Volume history: last 50 step-volumes
        vol_hist = self._volume_history[:, asset_id].copy()

        # Recent log-returns: last 28
        ret_hist = self._return_history[:, asset_id].copy()

        return np.concatenate([l2, price_hist, vol_hist, ret_hist])

    def _build_global_observation(self) -> NDArray[np.float64]:
        """Build 25-dim global features.

        Source: PLAN Part 5, lines 424-427

        Returns:
            Array of shape (25,).
        """
        obs = np.zeros(25, dtype=np.float64)

        # Episode progress [0, 1]
        obs[0] = self._step_count / max(self.config.episode_length, 1)

        # Regime one-hot (3)
        regime = self._price_process.get_regime()
        obs[1 + regime] = 1.0

        # Fee rate
        obs[4] = self.config.fee_rate

        # Cross-asset correlation estimates (10 values for upper triangle of 5x5)
        # Use recent return correlations as estimate
        if self._step_count > 5:
            recent_returns = self._return_history[-min(28, self._step_count) :]
            if recent_returns.shape[0] > 2:
                corr = np.asarray(np.corrcoef(recent_returns.T), dtype=np.float64)
                idx = 5
                for i in range(self._num_assets):
                    for j in range(i + 1, self._num_assets):
                        if idx < 15:
                            val = float(corr[i, j])
                            obs[idx] = val if np.isfinite(val) else 0.0
                            idx += 1

        # Portfolio value (normalized by initial cash)
        obs[15] = self._portfolio_value / max(self.config.initial_cash, 1.0)

        # Cash fraction
        if self._portfolio_value > 0:
            obs[16] = self._cash / self._portfolio_value
        else:
            obs[16] = 1.0

        # Market-wide stats (remaining slots 17-24)
        # Total volume, spread stats, etc.
        for i in range(self._num_assets):
            spread = self._order_books[i].get_spread()
            if spread is not None and i + 17 < 25:
                obs[17 + i] = spread

        # Volatility estimate (last slot)
        if self._step_count > 1:
            recent = self._return_history[-min(10, self._step_count) :]
            obs[22] = float(np.std(recent)) if recent.size > 0 else 0.0

        # Total book depth (bid + ask)
        for i in range(min(self._num_assets, 2)):
            obs[23 + i] = self._order_books[i].get_total_volume(
                OrderSide.BUY
            ) + self._order_books[i].get_total_volume(OrderSide.SELL)

        return obs

    def _build_opponent_observation(self) -> NDArray[np.float64]:
        """Build 4-dim opponent modeling features.

        Source: PLAN Part 4, lines 325-329

        Returns:
            Array of shape (4,).
        """
        obs = np.zeros(4, dtype=np.float64)

        # Aggregate order flow imbalance (10-step rolling)
        obs[0] = float(np.mean(self._order_flow_history))

        # Cancel rate (10-step rolling)
        obs[1] = float(np.mean(self._cancel_rate_history))

        # Volume concentration (Herfindahl index)
        # Sum of squared volume shares across assets
        volumes = [
            book.get_total_volume(OrderSide.BUY)
            + book.get_total_volume(OrderSide.SELL)
            for book in self._order_books
        ]
        total_vol = sum(volumes)
        if total_vol > 0:
            obs[2] = sum((v / total_vol) ** 2 for v in volumes)

        # Spread trend: current mean spread minus 10-step-ago mean spread
        # (history is updated once per step in _update_histories, not here,
        # since this method is called once per zoo agent)
        current_spreads = [
            self._order_books[i].get_spread() or 0.0
            for i in range(self._num_assets)
        ]
        current_mean_spread = float(np.mean(current_spreads))
        obs[3] = current_mean_spread - self._spread_history[0]

        return obs

    def _build_zoo_observation(
        self, asset_id: int = 0, agent: Any | None = None,
    ) -> NDArray[np.float64]:
        """Build a 156-dim observation for a zoo agent trading a specific asset.

        Each zoo agent sees the order book, price history, and volume for
        the asset it actually trades, not a hardcoded asset. The last dim
        is the agent's normalized inventory.

        Args:
            asset_id: Which asset this zoo agent trades.
            agent: The zoo agent (used for inventory). If None, inventory=0.

        Returns:
            Array of shape (156,).
        """
        # 148 per-asset + 3 regime one-hot + 4 opponent + 1 inventory
        asset_obs = self._build_per_asset_observation(asset_id)

        regime_onehot = np.zeros(3, dtype=np.float64)
        regime_onehot[self._price_process.get_regime()] = 1.0

        opponent_obs = self._build_opponent_observation()

        # Normalized inventory: agent.inventory / max_inventory
        max_inventory = 100.0  # default
        inventory_val = 0.0
        if agent is not None:
            inventory_val = getattr(agent, "inventory", 0.0)
            params = getattr(getattr(agent, "config", None), "params", None)
            if hasattr(params, "max_inventory"):
                max_inventory = float(params.max_inventory)
            elif hasattr(params, "max_position"):
                max_inventory = float(params.max_position)
        inv_feature = np.array(
            [inventory_val / max(max_inventory, 1.0)], dtype=np.float64,
        )

        return np.concatenate([asset_obs, regime_onehot, opponent_obs, inv_feature])

    # -----------------------------------------------------------------------
    # History and Portfolio Utilities
    # -----------------------------------------------------------------------

    def _update_histories(
        self,
        mid_prices: NDArray[np.float64],
        trades: list[Trade],
    ) -> None:
        """Update rolling history buffers after each step.

        Args:
            mid_prices: Current mid prices per asset.
            trades: All trades executed this step.
        """
        # Update price history (shift and append)
        self._price_history = np.roll(self._price_history, -1, axis=0)
        self._price_history[-1] = mid_prices

        # Update volume history
        step_volumes = np.zeros(self._num_assets, dtype=np.float64)
        for trade in trades:
            if 0 <= trade.asset_id < self._num_assets:
                step_volumes[trade.asset_id] += trade.quantity
        self._volume_history = np.roll(self._volume_history, -1, axis=0)
        self._volume_history[-1] = step_volumes

        # Update return history (log-returns)
        if self._step_count > 1:
            prev_prices = self._price_history[-2]
            safe_prev = np.where(prev_prices > 0, prev_prices, 1.0)
            log_returns = np.log(mid_prices / safe_prev)
            log_returns = np.where(np.isfinite(log_returns), log_returns, 0.0)
        else:
            log_returns = np.zeros(self._num_assets, dtype=np.float64)
        self._return_history = np.roll(self._return_history, -1, axis=0)
        self._return_history[-1] = log_returns

        # Update opponent modeling buffers
        total_buys = sum(
            1 for t in trades if t.buyer_agent_id != self._student_agent_id
        )
        total_sells = sum(
            1 for t in trades if t.seller_agent_id != self._student_agent_id
        )
        imbalance = (total_buys - total_sells) / max(total_buys + total_sells, 1)
        self._order_flow_history = np.roll(self._order_flow_history, -1)
        self._order_flow_history[-1] = imbalance

        # Cancel rate from event logs
        total_events = 0
        total_cancels = 0
        for book in self._order_books:
            events = book.get_event_log()
            recent = [e for e in events if e.timestamp == self._step_count]
            total_events += len(recent)
            total_cancels += sum(1 for e in recent if e.event_type == "CANCEL")
        cancel_rate = total_cancels / max(total_events, 1)
        self._cancel_rate_history = np.roll(self._cancel_rate_history, -1)
        self._cancel_rate_history[-1] = cancel_rate

        # Spread history (one update per step, not per agent)
        current_spreads = [
            self._order_books[i].get_spread() or 0.0
            for i in range(self._num_assets)
        ]
        self._spread_history = np.roll(self._spread_history, -1)
        self._spread_history[-1] = float(np.mean(current_spreads))

    def _get_mid_prices(
        self, fundamental_prices: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Get mid prices from order books, falling back to fundamentals.

        Args:
            fundamental_prices: Fallback prices if book is empty.

        Returns:
            Mid prices per asset, shape (num_assets,).
        """
        mid_prices = np.zeros(self._num_assets, dtype=np.float64)
        for i in range(self._num_assets):
            mid = self._order_books[i].get_mid_price()
            if mid is not None:
                mid_prices[i] = mid
            else:
                # One side of the book is empty. The fundamental price is the
                # only stable reference here: with the last trade price as
                # fallback, assets without a market maker drift to zero.
                mid_prices[i] = fundamental_prices[i]
        return mid_prices

    def _compute_current_weights(
        self, mid_prices: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute current portfolio weights from positions.

        Args:
            mid_prices: Current mid prices per asset.

        Returns:
            Weights array shape (num_assets + 1,) — stocks + cash.
        """
        weights = np.zeros(self._num_assets + 1, dtype=np.float64)
        if self._portfolio_value > 0:
            for i in range(self._num_assets):
                weights[i] = (
                    self._positions[i] * mid_prices[i]
                ) / self._portfolio_value
            weights[-1] = self._cash / self._portfolio_value
        else:
            weights[-1] = 1.0
        return weights

    def _build_info(self, trades: list[Trade]) -> dict[str, Any]:
        """Build the info dict returned by step() and reset().

        Args:
            trades: Trades executed this step.

        Returns:
            Dict with auxiliary information.
        """
        return {
            "step": self._step_count,
            "portfolio_value": self._portfolio_value,
            "weights": self._prev_weights.copy(),
            "cash": self._cash,
            "positions": self._positions.copy(),
            "regime": self._price_process.get_regime().name,
            "num_trades": len(trades),
            "mid_prices": self._price_history[-1].copy(),
            "fundamental_prices": self._price_process.get_prices(),
        }
