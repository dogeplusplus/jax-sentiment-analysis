import jax
import numpy as np
import jax.numpy as jnp

from einops import rearrange, repeat


def sinusoidal_embedding(shape, min_scale=1., max_scale=10000.):
    seq_len, d_feature = shape[-2:]
    pe = np.zeros((seq_len, d_feature), dtype=np.float32)
    position = rearrange(np.arange(0, seq_len), "p -> p 1")
    scale_factor = -np.log(max_scale / min_scale) / (d_feature)
    div_term = min_scale * np.exp(np.arange(0, d_feature, 2) * scale_factor)
    pe[:, 0:d_feature:2] = np.sin(position * div_term)
    pe[:, 1:d_feature:2] = np.cos(position * div_term)
    pe = rearrange(pe, "p d -> 1 p d")

    return jnp.array(pe)


def additive_positional_embedding(x):
    pos_emb = sinusoidal_embedding(x.shape)
    x = x + pos_emb
    return x


def rotary(x, m, d):
    thetas = jnp.power(10000, jnp.array([-2 * i / d for i in range(d // 2)]))
    thetas = repeat(thetas, "i -> (r i)", r=2)
    sine = jnp.sin(m * thetas)
    cosine = jnp.cos(m * thetas)

    inter = jnp.ravel(jnp.column_stack(-x[..., ::2], x[..., 1::2]))
    return x * cosine + inter * sine


def rotary_positional_embedding(x):
    d = x.shape[-1]

    phi_q = jax.nn.elu(x) + 1
    psi_k = jax.nn.elu(x) + 1

    numerator = jnp.dot(rotary(phi_q, m, d).T, rotary(psi_k, m, d))
    denominator = jnp.dot(phi_q.T, psi_k)
    return numerator / denominator

