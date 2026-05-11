from transformers import AutoTokenizer
from sentiment_analysis.dataset import prepare_dataset


def test_prepare_dataset():
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_loader, test_loader = prepare_dataset("imdb", tokenizer=tokenizer)

    assert len(train_loader) > 0
    assert len(test_loader) > 0

    batch = next(iter(train_loader))
    assert batch["input_ids"].shape == (512,)
    assert batch["labels"].shape == ()
