import jax
import pytest
import numpy as np
import jax.numpy as jnp
from jax import random

from sentiment_analysis.model import (
    FlaxTransformer,
    attn,
    init_attn,
    init_mhsa,
    mhsa,
    transformer_encoder,
    init_transformer_encoder,
    transformer_encoder_layer,
    init_transformer_block,
)


@pytest.mark.parametrize("hidden_size, seq_len, num_heads", [
    (32, 10, 4),
    (64, 4, 8),
    # Add more test cases as needed
])
def test_mhsa(hidden_size, seq_len, num_heads):
    # Generate a random input tensor
    input_tensor = np.random.randn(8, seq_len, hidden_size)

    # Call your attention function
    w = init_mhsa(hidden_size, num_heads, random.PRNGKey(0))

    output_tensor = mhsa(w["out"], w["heads"], input_tensor)

    # Assert that the output shape is correct
    expected_output_shape = (8, seq_len, hidden_size)
    assert output_tensor.shape == expected_output_shape


def test_attn():
    hidden_size = 32
    seq_len = 10
    num_heads = 4
    batch_size = 2
    input_tensor = np.random.randn(batch_size, seq_len, hidden_size)

    params = init_attn(
        dmodel=hidden_size,
        dk=hidden_size // num_heads,
        dv=hidden_size // num_heads,
        key=random.PRNGKey(0),
    )

    output_tensor = attn(params["q"], params["k"], params["v"], input_tensor)

    # Assert that the output shape is correct
    expected_output_shape = (batch_size, seq_len, hidden_size // num_heads)
    assert output_tensor.shape == expected_output_shape

def test_model_varied_output_for_large_batch():
    seed = 20
    np.random.seed(seed)
    input_tokens = np.random.randint(0, 10000, (16, 512))
    params = init_transformer_encoder(
        key=random.PRNGKey(0),
        num_layers=2,
        heads=4,
        ff_dim=256,
        embed_dim=32,
        vocab_size=10000,
    )
    output = transformer_encoder(params, input_tokens)
    pred = output > 0.5
    assert set(pred.squeeze().flatten().tolist()) == {True, False}


def test_flax_transformer():
    hidden_size = 32
    seq_len = 10
    num_heads = 4
    vocab_size = 10000
    batch_size = 2
    # Generate a random input tensor
    input_tensor = np.random.randint(0, vocab_size, (batch_size, seq_len))

    # Create an instance of FlaxTransformer
    transformer = FlaxTransformer(
        num_heads=num_heads,
        embed_dim=hidden_size,
        ff_dim=hidden_size,
        layers=2,
        vocab_size=vocab_size,
    )

    # Call the transformer on the input tensor
    params = transformer.init(random.PRNGKey(0), np.random.randint(0, vocab_size, (1, seq_len)))
    output_tensor = transformer.apply(params, input_tensor)
    # Assert that the output shape is correct
    expected_output_shape = (2, 1)

    assert output_tensor.shape == expected_output_shape
    


def test_transformer_encoder_layer():
    params = init_transformer_block(key=random.PRNGKey(0), embed_dim=32, ff_dim=64, heads=4)

    x = np.random.randn(4, 10, 32)

    out = transformer_encoder_layer(
        params["mhsa"],
        params["linear1"],
        params["linear2"],
        params["norm1"],
        params["norm2"],
        x
    )
    assert out.shape == (4, 10, 32)


@pytest.fixture
def setup_attn_params():
    # Set up the parameters for testing
    batch_size = 2
    seq_len = 4
    embed_dim = 8
    key = random.PRNGKey(0)
    
    # Initialize attention weights
    attn_params = init_attn(embed_dim, embed_dim, embed_dim, key)
    
    # Random input tensor
    x = random.normal(key, (batch_size, seq_len, embed_dim))
    
    return attn_params, x, batch_size, seq_len, embed_dim


def test_attention_weights(setup_attn_params):
    attn_params, x, batch_size, seq_len, embed_dim = setup_attn_params
    
    
    # Ensure that the attention weights (after softmax) behave correctly
    q = jax.jit(lambda wq, x: jnp.dot(x, wq["weight"]) + wq["bias"])(attn_params["q"], x)
    k = jax.jit(lambda wk, x: jnp.dot(x, wk["weight"]) + wk["bias"])(attn_params["k"], x)
    
    qk_dot = jnp.dot(q, jnp.transpose(k, axes=[0, 2, 1]))
    d_k = k.shape[-1]
    
    # Compute attention weights explicitly
    attn_weights = jax.nn.softmax(qk_dot / jnp.sqrt(d_k))
    
    # The sum of attention weights for each query across all keys should be 1
    assert jnp.allclose(jnp.sum(attn_weights, axis=-1), 1.0)

