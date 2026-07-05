import random
from collections import deque

import keras
import numpy as np
from keras import layers
from keras.models import Sequential, load_model
from keras.optimizers import Adam


@keras.saving.register_keras_serializable(package="crypto_rl")
class PositionalEncoding(layers.Layer):
	"""Adds a learned positional embedding to a (batch, steps, features) sequence."""

	def build(self, input_shape):
		self.pos_embedding = self.add_weight(
			name="pos_embedding",
			shape=(1, input_shape[1], input_shape[2]),
			initializer="random_normal",
			trainable=True,
		)

	def call(self, inputs):
		return inputs + self.pos_embedding


class Agent:
	def __init__(self, state_size, is_eval=False, model_name="", model_path=None, model_type="mlp"):
		self.state_size = state_size # normalized previous days
		self.action_size = 3 # sit, buy, sell
		self.memory = deque(maxlen=1000)
		self.inventory = []
		self.model_name = model_name
		self.model_path = model_path if model_path is not None else "models/"
		self.is_eval = is_eval
		self.model_type = model_type

		self.gamma = 0.95
		self.epsilon = 1.0
		self.epsilon_min = 0.01
		self.epsilon_decay = 0.995
		self.target_update_freq = 100
		self.train_steps = 0

		self.model = load_model(self.model_path + model_name) if is_eval else self._model()
		if not is_eval:
			self.target_model = keras.models.clone_model(self.model)
			self.target_model.set_weights(self.model.get_weights())

	def _model(self):
		if self.model_type == "transformer":
			return self._model_transformer()
		return self._model_mlp()

	def _model_mlp(self):
		model = Sequential()
		model.add(layers.Input(shape=(self.state_size,)))
		model.add(layers.Dense(units=64, activation="relu"))
		model.add(layers.Dense(units=32, activation="relu"))
		model.add(layers.Dense(units=16, activation="relu"))
		model.add(layers.Dense(units=8, activation="relu"))
		model.add(layers.Dense(self.action_size, activation="linear"))
		model.compile(loss="mse", optimizer=Adam(learning_rate=0.001))

		return model

	def _model_transformer(self, d_model=32, num_heads=2, key_dim=16, ff_dim=64, num_blocks=2, dropout=0.1):
		inputs = layers.Input(shape=(self.state_size, 1))
		x = layers.Dense(d_model)(inputs)
		x = PositionalEncoding()(x)

		for _ in range(num_blocks):
			# pre-LN self-attention block with residual connection
			attn_in = layers.LayerNormalization()(x)
			attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout)(attn_in, attn_in)
			x = layers.Add()([x, attn_out])

			# pre-LN feedforward block with residual connection
			ff_in = layers.LayerNormalization()(x)
			ff_out = layers.Dense(ff_dim, activation="relu")(ff_in)
			ff_out = layers.Dropout(dropout)(ff_out)
			ff_out = layers.Dense(d_model)(ff_out)
			x = layers.Add()([x, ff_out])

		x = layers.LayerNormalization()(x)
		x = layers.GlobalAveragePooling1D()(x)
		x = layers.Dense(16, activation="relu")(x)
		outputs = layers.Dense(self.action_size, activation="linear")(x)

		model = keras.Model(inputs, outputs)
		model.compile(loss="mse", optimizer=Adam(learning_rate=0.001))

		return model

	def act(self, state):
		if not self.is_eval and random.random() <= self.epsilon:
			return random.randrange(self.action_size)

		options = self.model.predict(state, verbose=0)
		return np.argmax(options[0])

	def expReplay(self, batch_size):
		mini_batch = random.sample(self.memory, batch_size)

		states = np.vstack([s for s, _, _, _, _ in mini_batch])
		next_states = np.vstack([ns for _, _, _, ns, _ in mini_batch])
		actions = np.array([a for _, a, _, _, _ in mini_batch])
		rewards = np.array([r for _, _, r, _, _ in mini_batch], dtype=np.float32)
		dones = np.array([d for _, _, _, _, d in mini_batch])

		q_next = self.target_model.predict(next_states, verbose=0)
		targets = rewards + self.gamma * np.amax(q_next, axis=1) * (~dones)

		target_f = self.model.predict(states, verbose=0)
		target_f[np.arange(batch_size), actions] = targets
		self.model.fit(states, target_f, epochs=1, verbose=0)

		self.train_steps += 1
		if self.train_steps % self.target_update_freq == 0:
			self.target_model.set_weights(self.model.get_weights())

		if self.epsilon > self.epsilon_min:
			self.epsilon *= self.epsilon_decay
