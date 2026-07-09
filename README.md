# Crypto Reinforcement Learning

Code is working but out of date: Implementation from 2019  
This is no financial advice!

Here we use reinforcement learning to create an agent that can give you hints on when to buy and sell crypto.

# Usage

From `src/reinforcement_learning/`:

```bash
# train (window of 10 days, 100 episodes) with the original MLP Q-network
python train.py ^GSPC 10 100

# train with the transformer Q-network
python train.py ^GSPC 10 100 --model-type transformer

# evaluate a saved model (architecture and window size are inferred from the file)
python evaluate.py ^GSPC_2011 model_ep100.keras
```

Run the tests from the repo root with `python -m pytest src/reinforcement_learning/tests`.

See [IMPROVEMENTS.md](IMPROVEMENTS.md) for the transformer architecture, the DQN fixes applied in 2026, and recommended next steps.

# Credit

The initial idea was from youtube video for reinforcement-learning on stock-prediction: https://www.youtube.com/watch?v=05NqKJ0v7EE  
The respective github-repo is https://github.com/llSourcell/Reinforcement_Learning_for_Stock_Prediction   
Today I would fork it and start from there, back in the day I didn't know better.
