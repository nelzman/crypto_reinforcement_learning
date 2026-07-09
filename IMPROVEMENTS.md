# Improvements

## Implemented

### Transformer Q-network
The agent now supports two architectures, selectable via `Agent(..., model_type="mlp"|"transformer")` or the `--model-type` flag on `train.py`:

- **mlp** (default): the original Dense(64/32/16/8) network, unchanged behavior.
- **transformer**: a small encoder (~30k parameters, CPU-friendly) defined in `Agent._model_transformer()`:
  - Input `(window, 1)` sequence of normalized price differences (`getStateSequence` in `functions.py`)
  - Dense projection to `d_model=32` + learned positional encoding (custom `PositionalEncoding` layer, registered as a Keras serializable so saved models load without `custom_objects`)
  - 2 pre-LN encoder blocks: `MultiHeadAttention(num_heads=2, key_dim=16)` and a 64-unit feedforward, both with residual connections and dropout 0.1
  - Final LayerNorm → global average pooling → Dense(16) → 3 linear Q-values

Unlike the MLP, which sees the window as an unordered feature vector, the attention layers can weight specific past days against each other, which is the right inductive bias for time-series state.

### DQN correctness and performance fixes
- **Random replay sampling**: `expReplay` previously trained on the *last contiguous* `batch_size` transitions (correlated samples, defeating the purpose of a replay buffer); it now uses `random.sample`.
- **Target network**: the TD bootstrap target is computed from a separate target network synced every 100 train steps, instead of the online network chasing its own moving predictions.
- **Vectorized replay**: one batched predict for targets, one batched predict for current Q-values, and a single `model.fit` per replay step — previously this was 2 predicts + 1 fit *per sample* in a Python loop.
- **Removed `time.sleep(0.1)`** from the replay step (an unconditional stall on every training step).
- **Symmetric reward**: selling at a loss now yields a negative reward (`data[t] - bought_price` instead of `max(..., 0)`), so the reward signal matches the profit objective being reported.
- **Keras 3 compatibility**: `Adam(learning_rate=...)` instead of the removed `lr=` argument; models are saved to `.keras` files (extension-less paths crash under Keras 3); `evaluate.py` infers the window size from `model.inputs[0].shape` instead of the removed `.as_list()` API.
- **Robust file I/O**: the data directory is resolved relative to `functions.py`, so training/tests work from any working directory, and the CSV file handle is closed properly.
- **Tests**: a pytest suite under `src/reinforcement_learning/tests/` covers state construction, both model types, the replay/target-sync step, and transformer save/load round-tripping.

## Recommended next steps (not implemented)

- **Modern RL stack**: wrap the trading loop in a [Gymnasium](https://gymnasium.farama.org/) `Env` and train with [stable-baselines3](https://stable-baselines3.readthedocs.io/) (DQN/PPO) instead of the hand-rolled loop — you get double DQN, prioritized replay, logging and checkpointing for free.
- **Richer features**: the state is only sigmoid-squashed close-price differences with a magic `/30` normalizer. Use log returns, OHLCV, and technical indicators, normalized per-window; the transformer's feature axis (`(window, n_features)`) is already shaped for this.
- **Live data source**: the Quandl `BCHARTS` feeds used by `crypto_data.ipynb` are discontinued; despite the repo name, only S&P 500 CSVs ship in `data/`. Use `ccxt` or exchange APIs for crypto OHLCV, or `yfinance` for equities.
- **Realistic backtesting**: add transaction costs/slippage, a strict train/validation/test time split, and benchmark against buy-and-hold before trusting any profit numbers.
- **Algorithmic upgrades**: double DQN (decouple action selection from evaluation in the target), dueling heads, prioritized replay, and reward scaling (raw dollar rewards make Q-values scale with price level).
- **Reproducibility & hygiene**: seed numpy/random/keras, replace `print` with logging, purge the ~200 legacy HDF5 checkpoints committed under `models/` (now gitignored for new `.keras` files), and fix the dead `makefile` targets (`start_app` points at a nonexistent `src.main`).
