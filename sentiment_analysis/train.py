import os
import jax
import optax
import numpy as np
import jax.numpy as jnp

import flax.linen as nn
from collections import Counter

from tqdm import tqdm, trange
from jax import random, jit
from transformers import AutoTokenizer

from sentiment_analysis.dataset import prepare_dataset
from sentiment_analysis.model import feed_forward_model, init_feed_forward_model, init_transformer_encoder, transformer_encoder, FlaxTransformer
from sentiment_analysis.pos_embedding import additive_positional_embedding


def train():
    key = random.PRNGKey(0)

    epochs = 20
    batch_size = 32

    layers = 2
    ff_dim = 1024
    embed_dim = 768
    heads = 8
    accumulation_steps = 4
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    vocab_size = tokenizer.vocab_size

    params = init_transformer_encoder(
        key, layers, heads, ff_dim, embed_dim, vocab_size,
    )
    # params = init_feed_forward_model(key, embed_dim, vocab_size, layers)

    optimizer = optax.adamw(1e-3)
    opt_state = optimizer.init(params)

    @jax.jit
    def bce_loss(params, x, y, mask):
        preds = transformer_encoder(params, x, mask)
        # preds = feed_forward_model(params, x)
        preds = jax.nn.sigmoid(preds)
        epsilon = 1e-7
        preds = jnp.clip(preds, epsilon, 1 - epsilon)
        cross_entropy = - (y * jnp.log(preds) + (1 - y) * jnp.log(1 - preds))
        return jnp.mean(cross_entropy)

    @jax.jit
    def update(params, opt_state, batch):
        loss, grads = jax.value_and_grad(bce_loss, argnums=0)(params, batch["input_ids"], batch["label"], batch["attention_mask"])
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss


    train_loader, val_loader = prepare_dataset("imdb", tokenizer)

    for e in trange(epochs):
        train_acc = []
        val_acc = []
        train_loss = []
        val_loss = []

        prediction_counts = {
            0: 0,
            1: 0,
        }

        desc = f"Train Epoch {e}"
        # Drop last batch to help with tracing?

        train_bar = tqdm(train_loader.shuffle().iter(batch_size=batch_size, drop_last_batch=True), desc=desc)
        for batch in train_bar:
            params, opt_state, loss = update(params, opt_state, batch)
            pred = transformer_encoder(params, batch["input_ids"], batch["attention_mask"])
            # pred = feed_forward_model(params, batch["input_ids"])
            pred = pred > 0

            prediction_counts[0] += (pred == 0).sum().item()
            prediction_counts[1] += (pred == 1).sum().item()

            accuracy = jnp.mean(batch["label"] == pred)
            train_acc.append(accuracy.item())
            train_loss.append(loss.item())
            train_bar.set_postfix({
                "loss": np.mean(train_loss),
                "accuracy": np.mean(train_acc),
                "prediction_counts": prediction_counts,
            })

        # desc = f"Valid Epoch {e}"
        # val_bar = tqdm(val_loader.iter(batch_size=batch_size, drop_last_batch=True), desc=desc)
        # for batch in val_bar:
        #     loss = bce_loss(params, batch["input_ids"], batch["label"])
        #     pred = transformer_encoder(params, batch["input_ids"]) > 0.5
        #     # pred = feed_forward_model(params, batch["input_ids"]) > 0.5
        #     accuracy = jnp.mean(batch["label"] == pred)
        #     val_acc.append(accuracy.item())
        #     val_loss.append(loss.item())
        #     val_bar.set_postfix({
        #         "loss": np.mean(val_loss),
        #         "accuracy": np.mean(val_acc),
        #     })


if __name__ == "__main__":
    train()
    # test_flax_transformer()

    # pos_encoding = sinusoidal_embedding((1, 96, 48))[0]
    # import matplotlib.pyplot as plt
    # plt.imshow(pos_encoding.T, cmap="RdGy")
    # plt.show()