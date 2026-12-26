import json

from src.data import create_dataloaders
from src.data.tokenization import SimpleTokenizer

PAD, UNK, START, END = 0, 1, 2, 3


def test_batches_hold_padded_source_ids_and_framed_target_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pairs = [
        {"src": "das ist gut", "tgt": "that is good"},
        {"src": "das ist ein haus", "tgt": "that is a house"},
    ]
    for name, column in (("german", "src"), ("english", "tgt")):
        tokenizer = SimpleTokenizer()
        tokenizer.build_vocabulary([pair[column] for pair in pairs])
        tokenizer.save(f"{name}.pkl")
    val_pairs = [pairs[0], {"src": "das ist neu hier", "tgt": "that is good"}]
    for name, content in (("train", pairs), ("val", val_pairs)):
        with open(f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(content, f)

    _, val_loader, vocab_sizes, (german, english) = create_dataloaders(
        "train.json", "val.json", "german.pkl", "english.pkl", batch_size=2
    )
    src_batch, tgt_batch = next(iter(val_loader))

    das, ist, gut = german.encode("das ist gut")
    that, is_, good = english.encode("that is good")
    assert vocab_sizes == (4 + 5, 4 + 5)
    assert src_batch.tolist() == [[das, ist, gut, PAD], [das, ist, UNK, UNK]]
    assert tgt_batch.tolist() == [[START, that, is_, good, END]] * 2
    assert english.decode(tgt_batch[0].tolist()) == "that is good"
