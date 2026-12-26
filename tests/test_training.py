import json

import matplotlib

matplotlib.use("Agg")

import torch

from scripts import build_tokenizers, inference, train


class TinyConfig(train.Config):
    EMBED_SIZE = 8
    HIDDEN_SIZE = 16
    BATCH_SIZE = 4
    NUM_EPOCHS = 2
    DEVICE = torch.device("cpu")


def test_padding_does_not_count_in_the_loss():
    criterion, _, _ = train.initialize_training(torch.nn.Linear(1, 1), TinyConfig())
    logits = torch.randn(3, 6)

    padded = criterion(logits, torch.tensor([4, 5, 0]))

    assert torch.equal(padded, criterion(logits[:2], torch.tensor([4, 5])))


def test_training_saves_a_model_that_inference_can_load(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "Config", TinyConfig)
    pairs = [
        {"src": "das ist gut", "tgt": "that is good"},
        {"src": "das ist ein haus", "tgt": "that is a house"},
    ] * 4
    (tmp_path / "data").mkdir()
    for name in ("train_pairs", "val_pairs"):
        (tmp_path / "data" / f"{name}.json").write_text(json.dumps(pairs))

    build_tokenizers.create_tokenizers()
    train.main()

    translator = inference.Seq2SeqTranslator(device=torch.device("cpu"))
    assert translator.model.encoder.lstm.hidden_size == TinyConfig.HIDDEN_SIZE
