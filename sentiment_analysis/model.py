import jax
import jax.numpy as jnp
import flax.linen as nn

from jax import random, jit

from sentiment_analysis.pos_embedding import additive_positional_embedding


def kaiming_uniform(key, shape, dtype=jnp.float32):
    fan_in = shape[1]
    bound = jnp.sqrt(6.0 / fan_in)
    return random.uniform(key, shape, dtype, minval=-bound, maxval=bound)


def init_linear(m, n, key, bias=False):
    if bias:
        return {
            "weight": kaiming_uniform(key, (m, n)),
            "bias": jnp.zeros((n,)),
        }
    else:
        return {
            "weight": kaiming_uniform(key, (m, n)),
            "bias": None,
        }


def init_attn(dmodel, dk, dv, key):
    k1, k2, k3 = random.split(key, 3)
    params = {
        "q": init_linear(dmodel, dk, k1),
        "k": init_linear(dmodel, dk, k2),
        "v": init_linear(dmodel, dv, k3),       
    }
    return params


def init_mhsa(embed_dim, heads, key):
    key_out, key = random.split(key, 2)
    keys = random.split(key, heads)
    params = {
        "heads": [init_attn(embed_dim, embed_dim // heads, embed_dim // heads, key) for key in keys],
        "out": init_linear(embed_dim, embed_dim, key_out),
    }
    return params


def init_layer_norm(dims):
    params = {
        "weight": jnp.ones(dims),
        "bias": jnp.zeros(dims),
    }
    return params


def init_transformer_block(key, embed_dim, ff_dim, heads):
    k1, k2, k3 = random.split(key, 3)
    params = {
        "mhsa": init_mhsa(embed_dim, heads, k1),
        "linear1": init_linear(embed_dim, ff_dim, k2),
        "linear2": init_linear(ff_dim, embed_dim, k3),
        "norm1": init_layer_norm(embed_dim),
        "norm2": init_layer_norm(embed_dim),
    }

    return params


def init_transformer_encoder(key, num_layers, heads, ff_dim, embed_dim, vocab_size):
    k_blocks, k_emb, k_pre, k_cls = random.split(key, 4)
    keys = random.split(k_blocks, num_layers)
    params = {
        "transformer_encoder": [
            init_transformer_block(k, embed_dim, ff_dim, heads) for k in keys
        ],
        "embedding": init_linear(vocab_size, embed_dim, k_emb, bias=False),
        "pre_classifier": init_linear(embed_dim, embed_dim, k_pre),
        "classifier": init_linear(embed_dim, 1, k_cls),
    }
    return params


@jit
def linear(weights, biases, x):
    if biases is None:
        return jnp.matmul(x, weights)
    else:
        return jnp.matmul(x, weights) + biases


@jit
def attn(wq, wk, wv, x, mask=None):
    q = linear(wq["weight"], wq["bias"], x)
    k = linear(wk["weight"], wk["bias"], x)
    v = linear(wv["weight"], wv["bias"], x)

    d_k = k.shape[-1]
    qk = jnp.matmul(q, jnp.transpose(k, axes=[0, 2, 1]))
    if mask is not None:
        # mask: (batch, seq_len) -> (batch, 1, seq_len), 0 = padding to be masked out
        qk = qk + (1 - mask[:, None, :]) * -1e9
    weights = jax.nn.softmax(qk / jnp.sqrt(d_k))
    out = jnp.matmul(weights, v)
    return out


@jit
def mhsa(w_o, w_h, x, mask=None):
    heads = [attn(param["q"], param["k"], param["v"], x, mask) for param in w_h]
    heads = jnp.concatenate(heads, axis=-1)
    out = linear(w_o["weight"], w_o["bias"], heads)
    return out


@jit
def layer_norm(x, gamma, beta, eps = 1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)

    return gamma * (x - mean) / jnp.sqrt(var + eps) + beta

@jit
def transformer_encoder_layer(w_mhsa, w_linear1, w_linear2, w_norm1, w_norm2, x, mask=None):
    residual = x
    x = mhsa(w_mhsa["out"], w_mhsa["heads"], x, mask)
    x = x + residual
    x = layer_norm(x, w_norm1["weight"], w_norm1["bias"])
    residual = x
    x = linear(w_linear1["weight"], w_linear1["bias"], x)
    x = jax.nn.relu(x)
    x = linear(w_linear2["weight"], w_linear2["bias"], x)
    x = x + residual
    x = layer_norm(x, w_norm2["weight"], w_norm2["bias"])
    return x


@jit
def transformer_encoder(params, x, mask=None):
    x = jax.nn.one_hot(x, num_classes=params["embedding"]["weight"].shape[0])
    x = linear(params["embedding"]["weight"], 0, x)

    x = additive_positional_embedding(x)

    for block in params["transformer_encoder"]:
        x = transformer_encoder_layer(
            block["mhsa"],
            block["linear1"],
            block["linear2"],
            block["norm1"],
            block["norm2"],
            x,
            mask,
        )

    
    # pool over sequence dimension
    x = jnp.mean(x, axis=1)
    x = linear(params["pre_classifier"]["weight"], params["pre_classifier"]["bias"], x)
    x = jax.nn.relu(x)
    out = linear(params["classifier"]["weight"], params["classifier"]["bias"], x)
    return out


def init_feed_forward_model(key, embed_dim, vocab_size, num_layers):
    emb_key, class_key, intermediate_key = random.split(key, 3)
    intermediate_keys = jax.random.split(intermediate_key, num_layers)

    params = {
        "embedding": init_linear(vocab_size, embed_dim, emb_key),
        "intermediate": [init_linear(embed_dim, embed_dim, intermediate_keys[i]) for i in range(num_layers)],
        "classifier": init_linear(embed_dim, 1, class_key),
    }
    return params


def feed_forward_model(params, x):
    x = jax.nn.one_hot(x, num_classes=params["embedding"]["weight"].shape[0])
    x = linear(params["embedding"]["weight"], params["embedding"]["bias"], x)
    for layer in params["intermediate"]:
        x = jax.nn.relu(linear(layer["weight"], layer["bias"], x))
    x = linear(params["classifier"]["weight"], params["classifier"]["bias"], x)
    # x = jax.nn.sigmoid(x)
    return x


class FlaxTransformer(nn.Module):
    num_heads: int
    embed_dim: int
    ff_dim: int
    layers: int
    vocab_size: int

    @nn.compact
    def __call__(self, x, training=False):
        x = nn.Embed(self.vocab_size, self.embed_dim)(x)
        x = additive_positional_embedding(x)

        for _ in range(self.layers):
            x = FlaxTransformerEncoderLayer(
                self.embed_dim, self.ff_dim, self.num_heads
            )(x)
            x = nn.Dropout(0.1)(x)
            
        # Reduce over the sequence dimension
        x = jnp.mean(x, axis=1)
        x = nn.Dense(1)(x)
        x = nn.sigmoid(x)
        return x


class FlaxTransformerEncoderLayer(nn.Module):
    embed_dim: int
    ff_dim: int
    num_heads: int

    @nn.compact
    def __call__(self, x):
        residual = x
        x = nn.MultiHeadDotProductAttention(num_heads=self.num_heads)(x)
        x = x + residual
        x = nn.LayerNorm()(x)

        residual = x
        x = nn.Dense(self.ff_dim)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.embed_dim)(x)
        x = x + residual
        x = nn.LayerNorm()(x)
        return x