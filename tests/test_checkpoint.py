import torch

from scripts import inference, train
from src.data.tokenization import SimpleTokenizer
from src.models import Decoder, Encoder, Seq2Seq

CPU = torch.device("cpu")


class TinyConfig(train.Config):
    EMBED_SIZE = 8
    HIDDEN_SIZE = 16
    NUM_LAYERS = 1
    DROPOUT = 0.0
    DEVICE = CPU


def save_tiny_checkpoint(path, vocab_sizes):
    model = train.initialize_model(TinyConfig(), vocab_sizes)
    _, optimizer, _ = train.initialize_training(model, TinyConfig())
    train.save_checkpoint(path, 0, model, optimizer, 1.0, TinyConfig(), vocab_sizes)
    return model


def assert_same_weights(model, other):
    weights, other_weights = model.state_dict(), other.state_dict()
    assert weights.keys() == other_weights.keys()
    for name in weights:
        assert torch.equal(weights[name], other_weights[name])


def test_a_model_can_be_rebuilt_from_its_checkpoint_alone(tmp_path):
    trained = save_tiny_checkpoint(tmp_path / "model.pt", vocab_sizes=(11, 13))

    checkpoint = torch.load(tmp_path / "model.pt", weights_only=True)
    sizes = checkpoint["config"]
    shared = [sizes[k] for k in ("embed_size", "hidden_size", "num_layers", "dropout")]
    rebuilt = Seq2Seq(
        Encoder(sizes["src_vocab_size"], *shared),
        Decoder(sizes["tgt_vocab_size"], *shared),
        CPU,
    )
    rebuilt.load_state_dict(checkpoint["model_state_dict"])

    assert_same_weights(trained, rebuilt)


def load_translator(tmp_path, monkeypatch, model_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    SimpleTokenizer().save("data/german_tokenizer.pkl")
    SimpleTokenizer().save("data/english_tokenizer.pkl")
    return inference.Seq2SeqTranslator(model_path, device=CPU)


def test_inference_reads_the_model_sizes_from_the_checkpoint(tmp_path, monkeypatch):
    trained = save_tiny_checkpoint(tmp_path / "model.pt", vocab_sizes=(4, 4))

    translator = load_translator(tmp_path, monkeypatch, tmp_path / "model.pt")

    assert_same_weights(trained, translator.model)
    assert not translator.model.training


def test_inference_still_loads_checkpoints_saved_without_sizes(tmp_path, monkeypatch):
    # the released checkpoint holds an empty Config object instead of the sizes
    default = inference.Config()
    model = Seq2Seq(
        Encoder(4, default.EMBED_SIZE, default.HIDDEN_SIZE, default.NUM_LAYERS, 0.0),
        Decoder(4, default.EMBED_SIZE, default.HIDDEN_SIZE, default.NUM_LAYERS, 0.0),
        CPU,
    )
    old = {"model_state_dict": model.state_dict(), "config": default}
    torch.save(old, tmp_path / "old.pt")

    translator = load_translator(tmp_path, monkeypatch, tmp_path / "old.pt")

    assert_same_weights(model, translator.model)
