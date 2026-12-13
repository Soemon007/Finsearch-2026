import copy
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from .backtest import backtester
from .metric import total_return, sharpe_ratio

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------
# Fixed definitions (part of the model, not tuned)
# ----------------------------------------------------------------------------
STATE_FEATURES = [
    "Price_SMA5_Ratio", "SMA5_SMA20_Ratio", "SMA20_SMA50_Ratio",
    "Momentum_5", "Momentum_10", "Volatility_10", "RSI_14", "MACD_Hist_Rel", "BB_PctB",
]
STATE_DIM = len(STATE_FEATURES) + 1   # + position flag
ACTION_DIM = 3                        # 0: Sell, 1: Hold, 2: Buy
ACTION_TO_SIGNAL = {2: 1, 1: 0, 0: -1}

# Trading rules: identical in the training env and the backtester
INITIAL_CASH = 100_000
TRANSACTION_COST = 0.0001
SLIPPAGE = 0.0002
STOP_LOSS = 0.03
TAKE_PROFIT = 0.15

VAL_FRACTION = 0.15   # last 15% of the train split, used for checkpoint selection
VOL_WINDOW = 10       # window for the reward's downside volatility
WHIPSAW_PENALTY = 0.001
HOLD_MARGIN = 0.10    # at evaluation, act only if one Q-value beats the others by this much

EPOCH_STEPS = 1544    # one full pass over the inner-train period; unit for eval and epsilon

# ----------------------------------------------------------------------------
# Training configuration (everything experiments may change)
# ----------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "seeds": [42, 7, 123, 2024, 2026],
    "total_steps": 40 * EPOCH_STEPS,    # gradient-step budget (validation peaks ~20-40 epochs)
    "eval_every": EPOCH_STEPS,          # validate every N env steps
    "episode_len": 500,                 # random 500-day windows (None = full path every episode)
    "select_window": 5,                 # checkpoint = best rolling mean of 5 validation scores
    "ensemble": True,                   # headline = Q-value average of all seeds
    "lr": 5e-4,
    "lr_schedule": "constant",          # "constant" or "cosine"
    "lr_min_frac": 0.1,                 # cosine decays to lr * lr_min_frac
    "weight_decay": 0.0,
    "hidden_dim": 64,
    "gamma": 0.99,
    "state_noise": 0.0,                 # std of Gaussian noise on normalised training states
    "epsilon_start": 1.0,
    "epsilon_decay": 0.97,              # per EPOCH_STEPS
    "epsilon_min": 0.02,
    "min_replay_size": 1000,
    "batch_size": 64,
    "buffer_size": 20_000,
    "tau": 0.005,
}


def make_config(base: dict | None = None, **overrides) -> dict:
    base = base or DEFAULT_CONFIG
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"Unknown config keys: {unknown}")
    return {**base, **overrides}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_backtest(signals, prices: pd.Series, transaction_cost: float = TRANSACTION_COST):
    """Backtest with the same rules the training env uses."""
    return backtester(
        signals, prices,
        initial_cash=INITIAL_CASH,
        transaction_cost=transaction_cost,
        slippage=SLIPPAGE,
        stop_loss=STOP_LOSS,
        take_profit=TAKE_PROFIT,
    )


def sharpe_from_values(values) -> float:
    """Annualised Sharpe (rf = 0) from a sequence of portfolio values."""
    values = np.asarray(values, dtype=np.float64)
    returns = values[1:] / values[:-1] - 1
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    return 0.0 if std == 0 else float(np.sqrt(252) * returns.mean() / std)


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def build_feature_frame(prices: pd.Series) -> pd.DataFrame:
    """Stationary technical features from a price series. Uses only past data."""
    df = pd.DataFrame({"Price": prices.astype(np.float64)})

    sma5 = df["Price"].rolling(5).mean()
    sma20 = df["Price"].rolling(20).mean()
    sma50 = df["Price"].rolling(50).mean()

    df["Price_SMA5_Ratio"] = df["Price"] / sma5 - 1
    df["SMA5_SMA20_Ratio"] = sma5 / sma20 - 1
    df["SMA20_SMA50_Ratio"] = sma20 / sma50 - 1

    df["Momentum_5"] = df["Price"].pct_change(5)
    df["Momentum_10"] = df["Price"].pct_change(10)
    df["Volatility_10"] = df["Price"].pct_change().rolling(10).std()

    # RSI(14), rescaled to [-1, 1]
    delta = df["Price"].diff()
    avg_gain = delta.clip(lower=0).rolling(14).mean()
    avg_loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    df["RSI_14"] = (rsi.fillna(50.0) - 50.0) / 50.0

    # MACD histogram relative to price
    ema12 = df["Price"].ewm(span=12, adjust=False).mean()
    ema26 = df["Price"].ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    df["MACD_Hist_Rel"] = (macd_line - signal_line) / df["Price"]

    # Bollinger %B, centred on 0
    bb_std = df["Price"].rolling(20).std()
    bb_upper = sma20 + 2 * bb_std
    bb_lower = sma20 - 2 * bb_std
    band_width = (bb_upper - bb_lower).replace(0, np.nan)
    df["BB_PctB"] = (df["Price"] - bb_lower) / band_width - 0.5

    return df


def prepare_features(train_prices: pd.Series, test_prices: pd.Series, verbose: bool = True):
    """Inner-train / validation / test frames + normalisation stats (from inner-train only)."""
    full_prices = pd.concat([train_prices, test_prices]).sort_index()
    full_features = build_feature_frame(full_prices).dropna()
    full_features[STATE_FEATURES] = full_features[STATE_FEATURES].astype(np.float32)

    train_df = full_features[full_features.index.isin(train_prices.index)]
    test_df = full_features[full_features.index.isin(test_prices.index)]
    assert len(test_df) == len(test_prices), "Test features must cover every test day"

    val_split = int(len(train_df) * (1 - VAL_FRACTION))
    inner_train_df = train_df.iloc[:val_split]
    val_df = train_df.iloc[val_split:]

    mean = inner_train_df[STATE_FEATURES].mean().values.astype(np.float32)
    std = inner_train_df[STATE_FEATURES].std().replace(0, 1e-6).values.astype(np.float32)

    if verbose:
        print(f"Inner-train rows: {len(inner_train_df)} | Validation rows: {len(val_df)} "
              f"| Test rows: {len(test_df)}")
    return inner_train_df, val_df, test_df, mean, std


# ----------------------------------------------------------------------------
# Environment (same trading rules as backtest.py)
# ----------------------------------------------------------------------------
class StockTradingEnv:
    def __init__(self, dataframe: pd.DataFrame, mean: np.ndarray, std: np.ndarray,
                 episode_len: int | None = None, state_noise: float = 0.0):
        norm = (dataframe[STATE_FEATURES].to_numpy(np.float32) - mean) / std
        self.features = norm.astype(np.float32)
        self.prices = dataframe["Price"].to_numpy(np.float64)
        self.n = len(self.prices)
        self.episode_len = episode_len
        self.state_noise = state_noise
        if episode_len is not None and episode_len >= self.n - 1:
            raise ValueError("episode_len must be shorter than the data")
        self.reset()

    def reset(self) -> np.ndarray:
        if self.episode_len is None:
            self.start, self.end = 0, self.n - 1
        else:
            self.start = random.randint(0, self.n - 1 - self.episode_len)
            self.end = self.start + self.episode_len
        self.current_step = self.start
        self.balance = float(INITIAL_CASH)
        self.shares_held = 0.0
        self.entry_price = None
        self.prev_action = 1
        self.net_worth = float(INITIAL_CASH)
        self.values = [self.net_worth]
        self.returns_history = deque(maxlen=VOL_WINDOW)
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        features = self.features[self.current_step]
        if self.state_noise > 0:
            noise = np.random.normal(0, self.state_noise, features.shape).astype(np.float32)
            features = features + noise
        position_flag = 1.0 if self.shares_held > 0 else 0.0
        return np.append(features, np.float32(position_flag)).astype(np.float32)

    def _sell_all(self, price: float) -> None:
        execution_price = price * (1 - SLIPPAGE)
        self.balance += self.shares_held * execution_price * (1 - TRANSACTION_COST)
        self.shares_held = 0.0
        self.entry_price = None

    def step(self, action: int):
        price = self.prices[self.current_step]

        # 1) Risk exits first
        exited = False
        if self.shares_held > 0:
            r = (price - self.entry_price) / self.entry_price
            if r <= -STOP_LOSS or r >= TAKE_PROFIT:
                self._sell_all(price)
                exited = True

        # 2) Agent action (2: Buy, 1: Hold, 0: Sell)
        if action == 2 and self.shares_held == 0 and not exited:
            execution_price = price * (1 + SLIPPAGE)
            self.shares_held = self.balance / (execution_price * (1 + TRANSACTION_COST))
            self.balance -= self.shares_held * execution_price * (1 + TRANSACTION_COST)
            self.entry_price = execution_price
        elif action == 0 and self.shares_held > 0:
            self._sell_all(price)

        # 3) Move to next day, mark to market
        self.current_step += 1
        done = self.current_step >= self.end

        next_price = self.prices[self.current_step]
        new_net_worth = self.balance + self.shares_held * next_price
        pct_return = (new_net_worth - self.net_worth) / (self.net_worth + 1e-8)
        self.returns_history.append(pct_return)

        # Reward: return scaled by recent downside volatility, minus whipsaw penalty
        downside = [r for r in self.returns_history if r < 0]
        downside_vol = float(np.std(downside)) if len(downside) >= 3 else 0.01
        downside_vol = max(downside_vol, 1e-4)

        whipsaw = WHIPSAW_PENALTY if (action != self.prev_action and 1 not in (action, self.prev_action)) else 0.0
        self.prev_action = action

        reward = float(np.clip(pct_return / downside_vol - whipsaw, -5.0, 5.0))

        self.net_worth = new_net_worth
        self.values.append(new_net_worth)
        next_state = None if done else self._get_state()
        return next_state, reward, done


# ----------------------------------------------------------------------------
# Network, replay buffer, agent
# ----------------------------------------------------------------------------
class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.feature_layer = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.ReLU())
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        return values + advantages - advantages.mean(dim=1, keepdim=True)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (
            np.array(state, dtype=np.float32),
            np.array(action, dtype=np.int64),
            np.array(reward, dtype=np.float32),
            np.array(next_state, dtype=np.float32),
            np.array(done, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(self, config: dict):
        self.cfg = config
        self.policy_net = DuelingQNetwork(STATE_DIM, ACTION_DIM, config["hidden_dim"]).to(device)
        self.target_net = DuelingQNetwork(STATE_DIM, ACTION_DIM, config["hidden_dim"]).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config["lr"],
                                    weight_decay=config["weight_decay"])
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(config["buffer_size"])
        self.epsilon = config["epsilon_start"]
        self.updates = 0

    def update_epsilon(self, step: int) -> None:
        c = self.cfg
        decayed = c["epsilon_start"] * c["epsilon_decay"] ** (step / EPOCH_STEPS)
        self.epsilon = max(c["epsilon_min"], decayed)

    def _update_lr(self) -> None:
        c = self.cfg
        if c["lr_schedule"] != "cosine":
            return
        progress = min(self.updates / c["total_steps"], 1.0)
        lr_min = c["lr"] * c["lr_min_frac"]
        lr = lr_min + 0.5 * (c["lr"] - lr_min) * (1 + math.cos(math.pi * progress))
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action for training."""
        if random.random() < self.epsilon:
            return random.randint(0, ACTION_DIM - 1)
        state_t = torch.as_tensor(state, device=device).unsqueeze(0)
        with torch.no_grad():
            return int(self.policy_net(state_t).argmax(dim=1).item())

    def train_step(self) -> None:
        c = self.cfg
        if len(self.memory) < max(c["batch_size"], c["min_replay_size"]):
            return

        states, actions, rewards, next_states, dones = self.memory.sample(c["batch_size"])
        states_t = torch.as_tensor(states, device=device)
        actions_t = torch.as_tensor(actions, device=device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, device=device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, device=device)
        dones_t = torch.as_tensor(dones, device=device).unsqueeze(1)

        q_values = self.policy_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            # Double DQN: policy net picks the action, target net evaluates it
            best_next = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states_t).gather(1, best_next)
            target_q = rewards_t + (1 - dones_t) * c["gamma"] * next_q

        loss = self.loss_fn(q_values, target_q)
        self._update_lr()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()
        self.updates += 1

        # Soft target update
        with torch.no_grad():
            for t_param, p_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                t_param.mul_(1 - c["tau"]).add_(c["tau"] * p_param)


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def nets_from_weights(weights_list: list, hidden_dim: int) -> list[nn.Module]:
    nets = []
    for weights in weights_list:
        net = DuelingQNetwork(STATE_DIM, ACTION_DIM, hidden_dim).to(device)
        net.load_state_dict(weights)
        net.eval()
        nets.append(net)
    return nets


def greedy_action(nets: list[nn.Module], state: np.ndarray) -> int:
    """Average Q-values over nets; act only if one beats the others by HOLD_MARGIN, else hold."""
    state_t = torch.as_tensor(state, device=device).unsqueeze(0)
    with torch.no_grad():
        q = torch.stack([net(state_t).squeeze(0) for net in nets]).mean(dim=0)
    sell_q, hold_q, buy_q = q.tolist()
    if buy_q > max(sell_q, hold_q) + HOLD_MARGIN:
        return 2
    if sell_q > max(buy_q, hold_q) + HOLD_MARGIN:
        return 0
    return 1


def run_policy(nets: list[nn.Module], env: StockTradingEnv) -> list[int]:
    """Greedy pass over the env. Returns one signal per day (last day padded with Hold)."""
    modes = [net.training for net in nets]
    for net in nets:
        net.eval()
    state, done, actions = env.reset(), False, []
    while not done:
        action = greedy_action(nets, state)
        actions.append(action)
        state, _, done = env.step(action)
    for net, mode in zip(nets, modes):
        net.train(mode)
    return [ACTION_TO_SIGNAL[a] for a in actions] + [0]


def select_checkpoint(val_scores: list[float], window: int) -> int:
    """Index of the checkpoint at the centre of the best rolling-mean window of validation scores."""
    scores = pd.Series(val_scores)
    window = max(1, min(window, len(scores)))
    end = int(scores.rolling(window).mean().idxmax())
    return end - window // 2


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_one_seed(seed: int, config: dict, inner_train_df, val_df, mean, std,
                   verbose: bool = True, keep_checkpoints: bool = False) -> dict:
    """Train one agent; record train/val Sharpe of the greedy policy at every evaluation."""
    set_seed(seed)
    train_env = StockTradingEnv(inner_train_df, mean, std,
                                episode_len=config["episode_len"], state_noise=config["state_noise"])
    train_eval_env = StockTradingEnv(inner_train_df, mean, std)   # full path, no noise
    val_env = StockTradingEnv(val_df, mean, std)
    agent = DQNAgent(config)

    curve, checkpoints = [], []
    step = 0
    while step < config["total_steps"]:
        state, done = train_env.reset(), False
        while not done and step < config["total_steps"]:
            agent.update_epsilon(step)
            action = agent.select_action(state)
            next_state, reward, done = train_env.step(action)
            if done:
                next_state = state   # placeholder; ignored because done=1
            agent.memory.push(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            step += 1

            if step % config["eval_every"] == 0:
                nets = [agent.policy_net]
                run_policy(nets, train_eval_env)
                run_policy(nets, val_env)
                point = {
                    "step": step,
                    "train_sharpe": sharpe_from_values(train_eval_env.values),
                    "val_sharpe": sharpe_from_values(val_env.values),
                    "train_value": train_eval_env.net_worth,
                    "val_value": val_env.net_worth,
                    "epsilon": agent.epsilon,
                }
                curve.append(point)
                checkpoints.append(copy.deepcopy(agent.policy_net.state_dict()))
                if verbose and len(curve) % 10 == 0:
                    print(f"  [seed {seed}] step {step:>7,} | train Sharpe {point['train_sharpe']:6.2f} "
                          f"| val Sharpe {point['val_sharpe']:6.2f} | val Rs.{point['val_value']:,.0f} "
                          f"| eps {agent.epsilon:.3f}")

    curve_df = pd.DataFrame(curve)
    idx = select_checkpoint(curve_df["val_sharpe"].tolist(), config["select_window"])
    result = {
        "seed": seed,
        "curve": curve_df,
        "selected_idx": idx,
        "weights": checkpoints[idx],
        "val_sharpe": float(curve_df["val_sharpe"].iloc[idx]),
        "train_sharpe": float(curve_df["train_sharpe"].iloc[idx]),
    }
    if keep_checkpoints:
        result["checkpoints"] = checkpoints
    return result


# ----------------------------------------------------------------------------
# Public entry points (called from main.py)
# ----------------------------------------------------------------------------
def dqn_modelling(train_prices: pd.Series, test_prices: pd.Series, config: dict | None = None):
    """Train one agent per seed; backtest every seed and the seed ensemble on the test split.

    Returns (portfolio, trades, headline, seed_results, ensemble). The headline is the
    ensemble if config["ensemble"] is True, else the seed with the best validation Sharpe.
    """
    config = config or DEFAULT_CONFIG
    inner_train_df, val_df, test_df, mean, std = prepare_features(train_prices, test_prices)
    test_env = StockTradingEnv(test_df, mean, std)

    seed_results = []
    for seed in config["seeds"]:
        print(f"\n=== Training seed {seed} ===")
        result = train_one_seed(seed, config, inner_train_df, val_df, mean, std)

        nets = nets_from_weights([result["weights"]], config["hidden_dim"])
        portfolio, trades = run_backtest(run_policy(nets, test_env), test_prices)
        result.update({
            "portfolio": portfolio,
            "trades": trades,
            "test_return": total_return(portfolio),
            "test_sharpe": sharpe_ratio(portfolio),
        })
        seed_results.append(result)
        print(f"Seed {seed} | checkpoint #{result['selected_idx'] + 1} | "
              f"val Sharpe {result['val_sharpe']:.3f} | test return {result['test_return']:.2%} "
              f"| test Sharpe {result['test_sharpe']:.3f}")

    # Ensemble: average the Q-values of every seed's selected network
    nets = nets_from_weights([r["weights"] for r in seed_results], config["hidden_dim"])
    portfolio, trades = run_backtest(run_policy(nets, test_env), test_prices)
    ensemble = {"seed": "ensemble", "portfolio": portfolio, "trades": trades,
                "test_return": total_return(portfolio), "test_sharpe": sharpe_ratio(portfolio)}

    headline = ensemble if config["ensemble"] else max(seed_results, key=lambda r: r["val_sharpe"])
    print(f"\nHeadline D3QN: {headline['seed']}")
    return headline["portfolio"], headline["trades"], headline, seed_results, ensemble


def dqn_summary(seed_results: list[dict], headline: dict, ensemble: dict | None = None,
                results_dir: str | Path = "results") -> None:
    """Print per-seed, mean ± std and ensemble test results; save plots and CSVs to results_dir."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    returns = np.array([r["test_return"] for r in seed_results])
    sharpes = np.array([r["test_sharpe"] for r in seed_results])

    print("\nD3QN test results by seed:")
    for r in seed_results:
        print(f"  seed {r['seed']:>4}: return {r['test_return']:7.2%} | Sharpe {r['test_sharpe']:6.3f}")
    print(f"  mean ± std : return {returns.mean():.2%} ± {returns.std():.2%} | "
          f"Sharpe {sharpes.mean():.3f} ± {sharpes.std():.3f}")
    if ensemble is not None:
        print(f"  ensemble   : return {ensemble['test_return']:7.2%} | Sharpe {ensemble['test_sharpe']:6.3f}")

    # Overfitting diagnostic: train vs validation Sharpe during training
    fig, ax = plt.subplots(figsize=(10, 5))
    for r in seed_results:
        c = r["curve"]
        line, = ax.plot(c["step"], c["train_sharpe"], alpha=0.8, label=f"train (seed {r['seed']})")
        ax.plot(c["step"], c["val_sharpe"], linestyle="--", color=line.get_color(),
                label=f"val (seed {r['seed']})")
    ax.set_title("D3QN: Train vs Validation Sharpe During Training")
    ax.set_xlabel("Gradient steps")
    ax.set_ylabel("Sharpe ratio (greedy policy)")
    ax.grid(True)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(results_dir / "dqn_train_vs_val.png", dpi=150)
    plt.close(fig)

    # Test equity curves
    fig, ax = plt.subplots(figsize=(12, 6))
    for r in seed_results:
        ax.plot(r["portfolio"]["PortfolioValue"], alpha=0.4, label=f"seed {r['seed']}")
    if ensemble is not None:
        ax.plot(ensemble["portfolio"]["PortfolioValue"], color="black", linewidth=2, label="ensemble")
    ax.set_title("D3QN Test Portfolio Value")
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Portfolio Value (Rs.)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "dqn_test_equity.png", dpi=150)
    plt.close(fig)

    headline["portfolio"].to_csv(results_dir / "dqn_portfolio.csv", index=False)
    headline["trades"].to_csv(results_dir / "dqn_trades.csv", index=False)
    rows = [{k: r[k] for k in ("seed", "val_sharpe", "train_sharpe", "test_return", "test_sharpe")}
            for r in seed_results]
    if ensemble is not None:
        rows.append({"seed": "ensemble", "test_return": ensemble["test_return"],
                     "test_sharpe": ensemble["test_sharpe"]})
    pd.DataFrame(rows).to_csv(results_dir / "dqn_seeds.csv", index=False)
    print(f"\nSaved D3QN plots and CSVs to {results_dir}")
