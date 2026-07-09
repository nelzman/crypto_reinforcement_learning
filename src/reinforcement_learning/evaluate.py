import sys

from agent.agent import Agent
from functions import formatPrice, getState, getStateSequence, getStockDataVec

if len(sys.argv) != 3:
	print("Usage: python evaluate.py [stock] [model]")
	exit()

stock_name, model_name = sys.argv[1], sys.argv[2]

agent = Agent(0, True, model_name)
input_shape = agent.model.inputs[0].shape # (batch, window) for the MLP, (batch, window, features) for the transformer
window_size = input_shape[1]
state_fn = getStateSequence if len(input_shape) == 3 else getState
agent.state_size = window_size

data = getStockDataVec(stock_name)
l = len(data) - 1

state = state_fn(data, 0, window_size + 1)
total_profit = 0
agent.inventory = []

for t in range(l):
	action = agent.act(state)

	# sit
	next_state = state_fn(data, t + 1, window_size + 1)

	if action == 1: # buy
		agent.inventory.append(data[t])
		print("Buy: " + formatPrice(data[t]))

	elif action == 2 and len(agent.inventory) > 0: # sell
		bought_price = agent.inventory.pop(0)
		total_profit += data[t] - bought_price
		print("Sell: " + formatPrice(data[t]) + " | Profit: " + formatPrice(data[t] - bought_price))

	state = next_state

	if t == l - 1:
		print("--------------------------------")
		print(stock_name + " Total Profit: " + formatPrice(total_profit))
		print("--------------------------------")
