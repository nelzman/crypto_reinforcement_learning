import numpy as np

from functions import getState, getStateSequence, getStockDataVec


def test_get_state_shape_and_range():
	data = [100.0, 102.0, 101.0, 105.0, 110.0, 108.0]
	state = getState(data, 4, 4)
	assert state.shape == (1, 3)
	assert np.all(state >= 0.0) and np.all(state <= 1.0)


def test_get_state_sequence_shape_and_values_match_flat_state():
	data = [100.0, 102.0, 101.0, 105.0, 110.0, 108.0]
	flat = getState(data, 4, 4)
	seq = getStateSequence(data, 4, 4)
	assert seq.shape == (1, 3, 1)
	np.testing.assert_allclose(seq[:, :, 0], flat)


def test_get_state_pads_left_edge_with_first_price():
	data = [100.0, 102.0, 101.0]
	state = getState(data, 0, 5)
	assert state.shape == (1, 4)
	# padded region has zero diffs -> sigmoid(0) == 0.5
	np.testing.assert_allclose(state[0, :3], 0.5)


def test_get_state_rising_prices_above_half_falling_below():
	data = [100.0, 110.0, 90.0]
	state = getState(data, 2, 3)
	assert state[0, 0] > 0.5 # rise
	assert state[0, 1] < 0.5 # fall


def test_get_stock_data_vec_loads_csv_independent_of_cwd():
	data = getStockDataVec("^GSPC_2011")
	assert len(data) > 200
	assert all(isinstance(x, float) for x in data[:5])
