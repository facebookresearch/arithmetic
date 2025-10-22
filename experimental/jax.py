import jax
import jax.numpy as jnp
import jax.random as jr
from flax import linen as nn
from flax.training import train_state
import optax
import time
from functools import partial


def generate_data(rng, B, d):
    rng1, rng2 = jr.split(rng)
    X = jr.normal(rng1, (B, d))
    y = jr.normal(rng2, (B, 1))
    return X, y


B = 640
d = 256
X, y = generate_data(jr.PRNGKey(0), B, d)


class MLPRegressor(nn.Module):
    hidden_layers: int = 2
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, x):
        for _ in range(self.hidden_layers):
            x = nn.Dense(self.hidden_dim)(x)
            x = nn.relu(x)
        x = nn.Dense(1)(x)
        return x


def create_train_state(rng, input_shape, hidden_layers=2, hidden_dim=1500):
    model = MLPRegressor(hidden_layers, hidden_dim)
    params = model.init(rng, jnp.ones((1, *input_shape)))["params"]
    tx = optax.adam(1e-5)
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)


@partial(jax.jit, donate_argnums=(0,))
def train_step(state, batch):
    def loss_fn(params):
        pred = state.apply_fn({"params": params}, batch[0])
        return jnp.mean((pred - batch[1]) ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    return state.apply_gradients(grads=grads), loss


@partial(jax.jit, static_argnames=("num_steps",))  # Mark num_steps as static
def train_multiple_steps(states, batch, num_steps):
    def body_fn(states, _):
        states, losses = vmapped_train_step(states, batch)
        return states, losses

    final_states, losses = jax.lax.scan(body_fn, states, None, length=num_steps)
    return final_states, losses


vmapped_train_step = jax.jit(jax.vmap(train_step, in_axes=(0, None)))
K = 1
rngs = jr.split(jr.PRNGKey(42), K)
init_fn = jax.vmap(create_train_state, in_axes=(0, None))
states = init_fn(rngs, (d,))


now = time.time()
print("ciao")
_, losses = train_multiple_steps(states, (X, y), 1000)
print(losses.shape)
print("Training time:", time.time() - now)
