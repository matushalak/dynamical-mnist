"""JAX CNN autoencoder with interchangeable causal latent dynamics.

Frames are [batch,time,channels,28,28]; latents are [batch,time,features].
The Mamba-1 block is a portable selective-SSM reference, without fused kernels.
"""
from __future__ import annotations
import math
from numbers import Integral
import jax
import jax.numpy as jnp

ARCHITECTURES = ("mlp", "transformer", "mamba")

def _linear(params, x):
    return x @ params["w"] + params["b"]


def _norm(params, x):
    centered = x - jnp.mean(x, axis=-1, keepdims=True)
    unit = centered * jax.lax.rsqrt(jnp.mean(centered * centered, axis=-1, keepdims=True) + 1e-5)
    return unit * params["scale"] + params["bias"]


def _causal_conv(params, x):
    """Depthwise temporal convolution, implemented with portable pointwise ops."""
    length = x.shape[1]
    taps = params["w"].shape[0]
    padded = jnp.pad(x, ((0, 0), (taps - 1, 0), (0, 0)))
    return sum(padded[:, taps - 1 - lag:taps - 1 - lag + length] * params["w"][lag]
               for lag in range(taps)) + params["b"]


def _positions(length, width):
    channel = jnp.arange(width, dtype=jnp.float32)
    phase = jnp.arange(length, dtype=jnp.float32)[:, None] * jnp.exp(
        -math.log(10000.0) * (2 * jnp.floor(channel / 2)) / width)
    return jnp.where((channel.astype(jnp.int32) % 2) == 0, jnp.sin(phase), jnp.cos(phase))


def _transformer(params, x):
    batch, length, width = x.shape
    heads = 4
    normed = _norm(params["norm1"], x)
    q, k, v = jnp.split(_linear(params["qkv"], normed), 3, axis=-1)
    q, k, v = (a.reshape(batch, length, heads, width // heads) for a in (q, k, v))
    score = jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(width // heads)
    causal = jnp.arange(length)[:, None] >= jnp.arange(length)[None, :]
    weight = jax.nn.softmax(jnp.where(causal, score, -1e9), axis=-1)
    attended = jnp.einsum("bhts,bshd->bthd", weight, v).reshape(batch, length, width)
    x = x + _linear(params["out"], attended)
    return x + _linear(params["ff2"], jax.nn.gelu(_linear(params["ff1"], _norm(params["norm2"], x))))


def _selective_recurrence(drive, delta, b, c, a, skip):
    """Serial selective-SSM reference; input shapes B,T,E and B,T,N."""
    def transition(state, token):
        u, dt, bt, ct = token
        decay = jnp.exp(dt[..., None] * a[None])
        state = decay * state + dt[..., None] * bt[:, None, :] * u[..., None]
        output = jnp.sum(state * ct[:, None, :], axis=-1) + skip * u
        return state, output

    initial = jnp.zeros((drive.shape[0], drive.shape[-1], a.shape[-1]), dtype=drive.dtype)
    tokens = tuple(value.swapaxes(0, 1) for value in (drive, delta, b, c))
    _, outputs = jax.lax.scan(transition, initial, tokens)
    return outputs.swapaxes(0, 1)


def _selective_parallel(drive, delta, b, c, a, skip):
    """Associative affine prefix scan for the same selective-SSM recurrence.

    Each token maps h to decay*h+insertion. Compose the left prefix with the
    right suffix as (right_decay*left_decay,
    right_decay*left_insertion+right_insertion). The prefix insertion is the
    state because h_0=0. This changes reduction order, not parameters/equations.
    """
    decay = jnp.exp(delta[..., None] * a[None, None])
    insertion = delta[..., None] * b[:, :, None, :] * drive[..., None]

    def compose(left, right):
        left_decay, left_insertion = left
        right_decay, right_insertion = right
        return right_decay * left_decay, right_decay * left_insertion + right_insertion

    _, states = jax.lax.associative_scan(compose, (decay, insertion), axis=1)
    return jnp.sum(states * c[:, :, None, :], axis=-1) + skip * drive


def _mamba(params, x):
    normed = _norm(params["norm"], x)
    drive, gate = jnp.split(_linear(params["in"], normed), 2, axis=-1)
    drive = jax.nn.silu(_causal_conv(params["conv"], drive))
    state_dim = params["A_log"].shape[-1]
    rank = params["dt"]["w"].shape[0]
    projected = _linear(params["select"], drive)
    delta = jax.nn.softplus(_linear(params["dt"], projected[..., :rank]))
    b = projected[..., rank:rank + state_dim]
    c = projected[..., rank + state_dim:]
    a = -jnp.exp(params["A_log"])

    outputs = _selective_parallel(drive, delta, b, c, a, params["skip"])
    mixed = outputs * jax.nn.silu(gate)
    return x + _linear(params["out"], mixed)


def _backbone(params, sequence, task_onehot=None):
    hidden = _linear(params["embedding"], sequence)
    if "task" in params:
        if task_onehot is None:
            raise ValueError("this model requires task_onehot with shape [batch, num_tasks]")
        task_onehot = jnp.asarray(task_onehot, dtype=hidden.dtype)
        if task_onehot.shape != (sequence.shape[0], params["task"]["embedding"].shape[0]):
            raise ValueError("task_onehot must have shape [batch, num_tasks]")
        task = params["task"]
        embedded = task_onehot @ task["embedding"]
        encoded = _linear(task["encoder_out"], jax.nn.gelu(
            _linear(task["encoder_in"], embedded)))
        hidden = hidden + encoded[:, None, :]
    elif task_onehot is not None:
        raise ValueError("initialize with num_tasks > 0 to supply task_onehot")
    family = next(iter(params["blocks"]))
    if family == "transformer":
        hidden = hidden + _positions(hidden.shape[1], hidden.shape[2])[None]
    for block in params["blocks"][family]:
        if family == "transformer":
            hidden = _transformer(block, hidden)
        elif family == "mamba":
            hidden = _mamba(block, hidden)
        else:
            hidden = hidden + _linear(block["out"], jax.nn.gelu(
                _linear(block["in"], _norm(block["norm"], hidden))))
    return _norm(params["norm"], hidden)


def init_model(key, architecture="mlp", channels=1, width=32, layers=2, latent_dim=32,
               num_tasks=0, task_embedding_dim=16):
    """Identical CNN architecture/initialization across dynamics families.

    The MLP uses the last four representations, flattened into a causal window.
    CNN weights are independent of dynamics initialization and architecture.
    Optional one-hot system IDs [B, num_tasks] pass through a learned embedding
    table and a two-layer GELU task encoder before entering only the dynamics
    backbone, broadcast at every time step. The image encoder must learn the
    digit-dependent observation view. Task IDs must use the same order in data,
    training and evaluation; unseen digit-task combinations can be held out.
    This conditioning does not enforce a rotation-equivariant representation.
    """
    if architecture not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}")
    for name, value in (("channels", channels), ("width", width),
                        ("layers", layers), ("latent_dim", latent_dim),
                        ("task_embedding_dim", task_embedding_dim)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(num_tasks, bool) or not isinstance(num_tasks, Integral) or num_tasks < 0:
        raise ValueError("num_tasks must be a nonnegative integer")
    if width % 4:
        raise ValueError("width must be divisible by 4")

    def normal(shape, scale):
        nonlocal key
        key, subkey = jax.random.split(key)
        return jax.random.normal(subkey, shape, dtype=jnp.float32) * scale

    def dense(n, m, gain=1., bias=0.):
        return {"w": normal((n, m), gain / math.sqrt(n)),
                "b": jnp.full((m,), bias, dtype=jnp.float32)}

    def norm(n):
        return {"scale": jnp.ones(n, dtype=jnp.float32),
                "bias": jnp.zeros(n, dtype=jnp.float32)}

    def backbone(input_size):
        nonlocal key
        blocks = []
        gain = 1 / math.sqrt(2 * layers)
        for _ in range(layers):
            if architecture == "transformer":
                block = {"norm1": norm(width), "norm2": norm(width),
                         "qkv": dense(width, 3 * width), "out": dense(width, width, gain),
                         "ff1": dense(width, 2 * width), "ff2": dense(2 * width, width, gain)}
            elif architecture == "mamba":
                inner, size, rank = 2 * width, 8, max(1, math.ceil(width / 16))
                delta = dense(rank, inner)
                key, subkey = jax.random.split(key)
                interval = jnp.exp(jax.random.uniform(subkey, (inner,),
                                  minval=math.log(.001), maxval=math.log(.1)))
                delta["b"] = jnp.log(jnp.expm1(interval))
                block = {"norm": norm(width), "in": dense(width, 2 * inner),
                         "conv": {"w": normal((4, inner), .5), "b": jnp.zeros(inner)},
                         "select": dense(inner, rank + 2 * size), "dt": delta,
                         "A_log": jnp.broadcast_to(jnp.log(jnp.arange(1, size + 1,
                                    dtype=jnp.float32)), (inner, size)),
                         "skip": jnp.ones(inner), "out": dense(inner, width, gain)}
            else:
                block = {"norm": norm(width), "in": dense(width, 2 * width),
                         "out": dense(2 * width, width, gain)}
            blocks.append(block)
        return {"embedding": dense(input_size, width), "blocks": {architecture: blocks},
                "norm": norm(width)}

    def conv(n, m):
        return {"w": normal((3, 3, n, m), math.sqrt(2 / (9 * n))),
                "b": jnp.zeros(m, dtype=jnp.float32)}

    # Initialize common visual modules first: identical key => identical weights.
    encoder = {"conv1": conv(channels, 8), "conv2": conv(8, 16),
               "out": dense(7 * 7 * 16, latent_dim)}
    decoder = {"in": dense(latent_dim, 7 * 7 * 16),
               "conv1": conv(16, 16), "conv2": conv(16, 8), "out": conv(8, channels)}
    decoder["out"]["b"] = jnp.full(channels, -2., dtype=jnp.float32)
    predictor = backbone(latent_dim * 4 if architecture == "mlp" else latent_dim)
    params = {"encoder": encoder, "decoder": decoder, "predictor": predictor,
              "next": dense(width, latent_dim, .1)}
    if num_tasks:
        predictor["task"] = {
            "embedding": normal((num_tasks, task_embedding_dim), .02),
            "encoder_in": dense(task_embedding_dim, width),
            "encoder_out": dense(width, width)}
    return params


def _conv(params, x, stride=1):
    return jax.lax.conv_general_dilated(
        x, params["w"], (stride, stride), "SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC")) + params["b"]


def encode(params, images):
    """Encode every frame independently; there is no temporal encoder."""
    if images.ndim != 5 or images.shape[-2:] != (28, 28):
        raise ValueError("frames must have shape [batch,time,channels,28,28]")
    batch, time, channels, _, _ = images.shape
    x = images.transpose(0, 1, 3, 4, 2).reshape(-1, 28, 28, channels)
    encoder = params["encoder"]
    x = jax.nn.gelu(_conv(encoder["conv1"], x, 2))
    x = jax.nn.gelu(_conv(encoder["conv2"], x, 2))
    return _linear(encoder["out"], x.reshape(batch, time, -1))


def predict(params, latent_history, task_onehot=None):
    """Predict z_(t+1) using z_<=t and optional one-hot system IDs [B,num_tasks]."""
    inputs = latent_history
    if "mlp" in params["predictor"]["blocks"]:
        padded = jnp.pad(inputs, ((0, 0), (3, 0), (0, 0)))
        inputs = jnp.concatenate([padded[:, lag:lag + inputs.shape[1]]
                                  for lag in range(4)], axis=-1)
    return latent_history + .1 * _linear(params["next"],
                                       _backbone(params["predictor"], inputs, task_onehot))


def decode(params, z):
    """Decode latent tokens into full-resolution frames using a shared CNN."""
    decoder = params["decoder"]
    batch, time = z.shape[:2]
    x = jax.nn.gelu(_linear(decoder["in"], z)).reshape(-1, 7, 7, 16)
    for name in ("conv1", "conv2"):
        x = jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)
        x = jax.nn.gelu(_conv(decoder[name], x))
    x = jax.nn.sigmoid(_conv(decoder["out"], x))
    return x.reshape(batch, time, 28, 28, -1).transpose(0, 1, 4, 2, 3)


def loss(params, images, key=None, task_onehot=None):
    """Legacy one-step objective, retained for compatibility.

    The benchmark and notebook train with autoregressive_loss instead.

    Deterministic model; key is accepted for training-loop compatibility.
    Optional task vectors condition dynamics; digit labels/states are not used.
    """
    if images.shape[1] < 2:
        raise ValueError("training needs at least two frames")
    z = encode(params, images)
    predicted = predict(params, z[:, :-1], task_onehot)
    recon = jnp.mean((decode(params, z) - images) ** 2)
    future = jnp.mean((decode(params, predicted) - images[:, 1:]) ** 2)
    consistency = jnp.mean((predicted - jax.lax.stop_gradient(z[:, 1:])) ** 2)
    return recon + future + .05 * consistency


def rollout_latents(params, context, horizon, task_onehot=None):
    """Autoregress in representation space, holding each sample's task ID fixed."""
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if context.shape[1] < 1:
        raise ValueError("context must contain at least one frame")
    length = context.shape[1]
    buffer = jnp.pad(context, ((0, 0), (0, horizon), (0, 0)))

    def step(index, history):
        prediction = predict(params, history, task_onehot)[:, length + index - 1]
        return history.at[:, length + index].set(prediction)

    buffer = jax.lax.fori_loop(0, horizon, step, buffer)
    return buffer[:, length:]


def rollout(params, context, horizon, task_onehot=None):
    """Encode context once and predict autonomously. Returns (images, latents).

    The caller supplies only observed context, never ground-truth future frames.
    The padded buffer has fixed shape for JIT; causal backbones cannot read its
    future positions. This simple reference recomputes history at each step.
    """
    latent = rollout_latents(params, encode(params, context), horizon, task_onehot)
    return decode(params, latent), latent


def autoregressive_loss(params, context, targets, reconstruction_weight=1.0,
                        task_onehot=None):
    """Joint pixel loss with gradients through the complete autonomous rollout.

    Targets are used only to score predicted pixels. The encoder sees context
    frames only; no future image/encoding enters the dynamics history. Both
    terms are means, so changing the horizon does not scale the loss weight.
    Return the objective and its two components for training diagnostics.
    """
    if (context.ndim != 5 or targets.ndim != 5 or context.shape[1] < 1
            or targets.shape[1] < 1 or context.shape[0] != targets.shape[0]
            or context.shape[2:] != targets.shape[2:]):
        raise ValueError("context and targets need matching nonempty frame batches")
    observed = encode(params, context)
    predicted = rollout_latents(params, observed, targets.shape[1], task_onehot)
    rendered = decode(params, jnp.concatenate((observed, predicted), axis=1))
    reconstruction = jnp.mean((rendered[:, :context.shape[1]] - context) ** 2)
    forecast = jnp.mean((rendered[:, context.shape[1]:] - targets) ** 2)
    return forecast + reconstruction_weight * reconstruction, {
        "forecast_mse": forecast, "reconstruction_mse": reconstruction}


def parameter_count(params):
    return sum(int(array.size) for array in jax.tree_util.tree_leaves(params))


