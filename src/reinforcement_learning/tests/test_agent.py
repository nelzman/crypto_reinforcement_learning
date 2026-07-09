import numpy as np
import pytest

from agent.agent import Agent
from functions import getState, getStateSequence

WINDOW = 10

STATE_FNS = {"mlp": getState, "transformer": getStateSequence}


def make_data(n=60, seed=0):
	rng = np.random.default_rng(seed)
	return list(100.0 + np.cumsum(rng.normal(0, 5, n)))


@pytest.mark.parametrize("model_type", ["mlp", "transformer"])
def test_model_outputs_q_value_per_action(model_type):
	agent = Agent(WINDOW, model_type=model_type)
	state = STATE_FNS[model_type](make_data(), 20, WINDOW + 1)
	q_values = agent.model.predict(state, verbose=0)
	assert q_values.shape == (1, agent.action_size)


@pytest.mark.parametrize("model_type", ["mlp", "transformer"])
def test_act_returns_valid_action(model_type):
	agent = Agent(WINDOW, model_type=model_type)
	agent.epsilon = 0.0 # force greedy path through the model
	state = STATE_FNS[model_type](make_data(), 20, WINDOW + 1)
	assert agent.act(state) in range(agent.action_size)


@pytest.mark.parametrize("model_type", ["mlp", "transformer"])
def test_exp_replay_runs_and_syncs_target_network(model_type):
	agent = Agent(WINDOW, model_type=model_type)
	agent.target_update_freq = 1 # sync on the first replay step
	data = make_data()
	state_fn = STATE_FNS[model_type]
	for t in range(40):
		state = state_fn(data, t, WINDOW + 1)
		next_state = state_fn(data, t + 1, WINDOW + 1)
		agent.memory.append((state, t % 3, float(t), next_state, t == 39))

	epsilon_before = agent.epsilon
	agent.expReplay(batch_size=8)

	assert agent.train_steps == 1
	assert agent.epsilon < epsilon_before
	for w_online, w_target in zip(agent.model.get_weights(), agent.target_model.get_weights()):
		np.testing.assert_array_equal(w_online, w_target)


def test_transformer_saves_and_loads_with_custom_layer(tmp_path):
	agent = Agent(WINDOW, model_type="transformer")
	model_file = "model_test.keras"
	agent.model.save(str(tmp_path / model_file))

	loaded = Agent(WINDOW, is_eval=True, model_name=model_file, model_path=str(tmp_path) + "/")
	state = getStateSequence(make_data(), 20, WINDOW + 1)
	np.testing.assert_allclose(
		loaded.model.predict(state, verbose=0),
		agent.model.predict(state, verbose=0),
		rtol=1e-5,
	)
