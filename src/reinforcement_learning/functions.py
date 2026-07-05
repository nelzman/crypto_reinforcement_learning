import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# scale applied to price differences before the sigmoid squashing
PRICE_DIFF_SCALE = 30.0


# prints formatted price
def formatPrice(n):
	return ("-$" if n < 0 else "$") + "{0:.2f}".format(abs(n))


# returns the vector containing stock data from a fixed file
def getStockDataVec(key):
	vec = []
	with open(os.path.join(DATA_DIR, key + ".csv"), "r") as f:
		lines = f.read().splitlines()

	for line in lines[1:]:
		vec.append(float(line.split(",")[4]))

	return vec


# returns the sigmoid
def sigmoid(x):
	return 1 / (1 + np.exp(-x))


def _stateFeatures(data, t, n):
	# builds the (n-1)-length feature vector of sigmoid-squashed price differences
	d = t - n + 1
	block = data[d:t + 1] if d >= 0 else np.append(-d * [data[0]], data[0:t + 1])  # pad with t0
	diffs = (np.asarray(block[1:], dtype=np.float32) - np.asarray(block[:-1], dtype=np.float32)) / PRICE_DIFF_SCALE
	# sigmoid saturates well before +/-60, and larger magnitudes overflow float32's exp
	return sigmoid(np.clip(diffs, -60.0, 60.0))


# returns an n-day state representation ending at time t, shape (1, n-1) — for the MLP model
def getState(data, t, n):
	return _stateFeatures(data, t, n)[np.newaxis, :]


# returns an n-day state representation ending at time t, shape (1, n-1, 1) — for the transformer model
def getStateSequence(data, t, n):
	return _stateFeatures(data, t, n)[np.newaxis, :, np.newaxis]
