import argparse
import os

from agent.agent import Agent
from functions import formatPrice, getState, getStateSequence, getStockDataVec

parser = argparse.ArgumentParser(description="Train a DQN trading agent.")
parser.add_argument("stock", help="name of the CSV in the data/ directory (without extension)")
parser.add_argument("window", type=int, help="number of past days in the state window")
parser.add_argument("episodes", type=int, help="number of training episodes")
parser.add_argument("--model-type", choices=["mlp", "transformer"], default="mlp",
					help="Q-network architecture (default: mlp)")
args = parser.parse_args()

stock_name, window_size, episode_count = args.stock, args.window, args.episodes
state_fn = getStateSequence if args.model_type == "transformer" else getState

agent = Agent(window_size, model_type=args.model_type)
data = getStockDataVec(stock_name)
l = len(data) - 1
batch_size = 32
os.makedirs("models", exist_ok=True)

for e in range(episode_count + 1):
	print("Episode " + str(e) + "/" + str(episode_count))
	state = state_fn(data, 0, window_size + 1)

	total_profit = 0
	agent.inventory = []

	for t in range(l):
		action = agent.act(state)

		# sit
		next_state = state_fn(data, t + 1, window_size + 1)
		reward = 0

		if action == 1: # buy
			agent.inventory.append(data[t])
			print("Buy: " + formatPrice(data[t]))

		elif action == 2 and len(agent.inventory) > 0: # sell
			bought_price = agent.inventory.pop(0)
			reward = data[t] - bought_price
			total_profit += data[t] - bought_price
			print("Sell: " + formatPrice(data[t]) + " | Profit: " + formatPrice(data[t] - bought_price))

		done = True if t == l - 1 else False
		agent.memory.append((state, action, reward, next_state, done))
		state = next_state

		if done:
			print("--------------------------------")
			print("Total Profit: " + formatPrice(total_profit))
			print("--------------------------------")

		if len(agent.memory) > batch_size:
			agent.expReplay(batch_size)

	if e % 10 == 0:
		agent.model.save("models/model_ep" + str(e) + ".keras")
