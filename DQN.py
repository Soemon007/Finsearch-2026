import copy
import os
import random
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from backtest import backtester
from metric import total_return, sharpe_ratio

# Constants
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [42, 7, 123, 2024, 2026]
STATE_FEATURES = [
    "Price_SMA5_Ratio", "SMA5_SMA20_Ratio", "SMA20_SMA50_Ratio",
    "Momentum_5", "Momentum_10", "Volatility_10", "RSI_14", "MACD_Hist_Rel", "BB_PctB",
]
STATE_DIM = len(STATE_FEATURES) + 1   # + position flag
ACTION_DIM = 3                        # 0: Sell, 1: Hold, 2: Buy
ACTION_TO_SIGNAL = {2: 1, 1: 0, 0: -1}

# Trading rules: must match what the backtester uses (passed explicitly below)
INITIAL_CASH = 100_000
TRANSACTION_COST = 0.0001
SLIPPAGE = 0.0002
STOP_LOSS = 0.03
TAKE_PROFIT = 0.15

VAL_FRACTION = 0.15   # last 15% of the train split, used for checkpoint selection
VOL_WINDOW = 10       # window for the reward's downside volatility
WHIPSAW_PENALTY = 0.001
HOLD_MARGIN = 0.10    # at evaluation, act only if one Q-value beats the others by this much

EPISODES = 150
BATCH_SIZE = 64
TAU = 0.005           # soft target update rate

RESULTS_DIR = "results"

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def run_backtest(signals, prices: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ Backtest with exactly the same rules the training env uses """

    return backtester(
        signals, prices,
        initial_cash=INITIAL_CASH,
        transaction_cost=TRANSACTION_COST,
        slippage=SLIPPAGE,
        stop_loss=STOP_LOSS,
        take_profit=TAKE_PROFIT,
    )

# Features
def build_feature_frame(prices: pd.Series) -> pd.DataFrame:
    """ Stationary technical features from a price series. Uses only past data """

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

def prepare_features(train_prices: pd.Series, test_prices: pd.Series):
    """ Build inner-train / validation / test frames and normalisation stats (from inner-train only) """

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

    print(f"Inner-train rows: {len(inner_train_df)} | Validation rows: {len(val_df)} "
          f"| Test rows: {len(test_df)}")
    
    return inner_train_df, val_df, test_df, mean, std

# Environment (same trading rules as backtest.py)
class StockTradingEnv:

    def __init__(self, dataframe: pd.DataFrame, mean: np.ndarray, std: np.ndarray):
        self.df = dataframe.reset_index(drop=True)
        self.mean = mean
        self.std = std
        self.reset()

    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.balance = float(INITIAL_CASH)
        self.shares_held = 0.0
        self.entry_price = None
        self.prev_action = 1
        self.net_worth = float(INITIAL_CASH)
        self.returns_history = deque(maxlen=VOL_WINDOW)
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        raw = self.df.loc[self.current_step, STATE_FEATURES].values.astype(np.float32)
        norm = (raw - self.mean) / self.std
        position_flag = np.float32(1.0 if self.shares_held > 0 else 0.0)
        return np.append(norm, position_flag).astype(np.float32)

    def _sell_all(self, price: float) -> None:
        execution_price = price * (1 - SLIPPAGE)
        self.balance += self.shares_held * execution_price * (1 - TRANSACTION_COST)
        self.shares_held = 0.0
        self.entry_price = None

    def step(self, action: int):
        price = self.df.loc[self.current_step, "Price"]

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
        done = self.current_step >= len(self.df) - 1

        next_price = self.df.loc[self.current_step, "Price"]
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
        next_state = None if done else self._get_state()
        
        return next_state, reward, done

# Network, replay buffer, agent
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

    def __init__(self, capacity: int = 20_000):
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

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 lr: float = 5e-4, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_decay: float = 0.97, epsilon_min: float = 0.02,
                 min_replay_size: int = 1000, hidden_dim: int = 64, tau: float = TAU):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.min_replay_size = min_replay_size
        self.tau = tau

        self.policy_net = DuelingQNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_net = DuelingQNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer()

    def select_action(self, state: np.ndarray) -> int:
        """ Epsilon-greedy action for training """

        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        state_t = torch.as_tensor(state, device=device).unsqueeze(0)
        with torch.no_grad():
            return int(self.policy_net(state_t).argmax(dim=1).item())

    def train_step(self, batch_size: int = BATCH_SIZE) -> None:

        if len(self.memory) < max(batch_size, self.min_replay_size):
            return

        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)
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
            target_q = rewards_t + (1 - dones_t) * self.gamma * next_q

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        # Soft target update
        with torch.no_grad():
            for t_param, p_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                t_param.mul_(1 - self.tau).add_(self.tau * p_param)

    def update_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

# Evaluation helpers
def greedy_action(agent: DQNAgent, state: np.ndarray) -> int:
    """ Evaluation policy: act only when one Q-value beats the others by HOLD_MARGIN, else hold """

    state_t = torch.as_tensor(state, device=device).unsqueeze(0)
    with torch.no_grad():
        sell_q, hold_q, buy_q = agent.policy_net(state_t).squeeze(0).tolist()
    if buy_q > max(sell_q, hold_q) + HOLD_MARGIN:
        return 2
    if sell_q > max(buy_q, hold_q) + HOLD_MARGIN:
        return 0
    
    return 1

def run_policy(agent: DQNAgent, env: StockTradingEnv) -> list[int]:
    """ Greedy pass over the env. Returns one signal per day (last day padded with Hold) """

    agent.policy_net.eval()
    state, done, actions = env.reset(), False, []
    while not done:
        action = greedy_action(agent, state)
        actions.append(action)
        state, _, done = env.step(action)
    agent.policy_net.train()

    return [ACTION_TO_SIGNAL[a] for a in actions] + [0]

def agent_from_weights(weights) -> DQNAgent:

    agent = DQNAgent()
    agent.policy_net.load_state_dict(weights)

    return agent

# Training
def train_one_seed(seed: int, inner_train_df, val_df, mean, std, verbose: bool = True):

    set_seed(seed)
    train_env = StockTradingEnv(inner_train_df, mean, std)
    val_env = StockTradingEnv(val_df, mean, std)
    agent = DQNAgent()

    best_val = -np.inf
    best_weights = copy.deepcopy(agent.policy_net.state_dict())
    history = []

    for episode in range(1, EPISODES + 1):
        state, done = train_env.reset(), False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done = train_env.step(action)
            if done:
                next_state = state   # placeholder; ignored because done=1
            agent.memory.push(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state

        agent.update_epsilon()
        history.append(train_env.net_worth)

        run_policy(agent, val_env)
        val_net_worth = val_env.net_worth   # env uses the same rules as the backtester
        if val_net_worth > best_val:
            best_val = val_net_worth
            best_weights = copy.deepcopy(agent.policy_net.state_dict())

        if verbose and episode % 10 == 0:
            print(f"  [seed {seed}] Episode {episode:03d}/{EPISODES} | "
                  f"Train: Rs.{train_env.net_worth:,.0f} | Val: Rs.{val_net_worth:,.0f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    return best_weights, best_val, history

# Public entry points (called from main.py)
def dqn_modelling(train_prices: pd.Series, test_prices: pd.Series):
    """ Train one D3QN per seed, backtest every seed on test, and pick the best-on-validation seed """

    inner_train_df, val_df, test_df, mean, std = prepare_features(train_prices, test_prices)
    test_env = StockTradingEnv(test_df, mean, std)

    seed_results = []
    best = None

    for seed in SEEDS:
        print(f"\n=== Training seed {seed} ===")
        weights, val_net_worth, history = train_one_seed(seed, inner_train_df, val_df, mean, std)

        signals = run_policy(agent_from_weights(weights), test_env)
        portfolio, trades = run_backtest(signals, test_prices)

        result = {
            "seed": seed,
            "val_net_worth": val_net_worth,
            "test_return": total_return(portfolio),
            "test_sharpe": sharpe_ratio(portfolio),
            "portfolio": portfolio,
            "trades": trades,
            "history": history,
        }
        seed_results.append(result)
        print(f"Seed {seed} | Val: Rs.{val_net_worth:,.0f} | "
              f"Test return: {result['test_return']:.2%} | Test Sharpe: {result['test_sharpe']:.3f}")

        if best is None or val_net_worth > best["val_net_worth"]:
            best = result

    print(f"\nSelected seed {best['seed']} (best on validation) for the headline result.")

    return best["portfolio"], best["trades"], best, seed_results

def dqn_summary(seed_results: list[dict], best: dict) -> None:
    """ Print per-seed and aggregate test results, plot, and save to results/ """
    
    returns = np.array([r["test_return"] for r in seed_results])
    sharpes = np.array([r["test_sharpe"] for r in seed_results])

    print("\nD3QN test results by seed:")
    for r in seed_results:
        print(f"  seed {r['seed']:>4}: return {r['test_return']:7.2%} | Sharpe {r['test_sharpe']:6.3f}")
    print(f"  mean ± std : return {returns.mean():.2%} ± {returns.std():.2%} | "
          f"Sharpe {sharpes.mean():.3f} ± {sharpes.std():.3f}")

    plt.figure(figsize=(10, 5))
    plt.plot(best["history"], color="green", label=f"Train net worth (seed {best['seed']})")
    plt.axhline(INITIAL_CASH, color="r", linestyle="--", label="Initial cash")
    plt.title("D3QN Net Worth per Training Episode")
    plt.xlabel("Episode")
    plt.ylabel("Portfolio Value (Rs.)")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(12, 6))
    for r in seed_results:
        plt.plot(r["portfolio"]["PortfolioValue"], alpha=0.4, label=f"seed {r['seed']}")
    plt.plot(best["portfolio"]["PortfolioValue"], color="black", linewidth=2, label="selected")
    plt.title("D3QN Test Portfolio Value (all seeds)")
    plt.xlabel("Trading Day")
    plt.ylabel("Portfolio Value (Rs.)")
    plt.legend()
    plt.grid(True)
    plt.show()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    best["portfolio"].to_csv(os.path.join(RESULTS_DIR, "dqn_portfolio.csv"), index=False)
    best["trades"].to_csv(os.path.join(RESULTS_DIR, "dqn_trades.csv"), index=False)
    print(f"\nSaved results to {RESULTS_DIR}/")
