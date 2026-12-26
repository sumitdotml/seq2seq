import json

from scripts import data_preparation


def test_wmt19_is_requested_by_its_full_id_and_filtered(tmp_path, monkeypatch):
    kept = {"de": "das ist gut", "en": "that is good"}
    too_short = {"de": "gut", "en": "good"}
    markup = {"de": "das ist <b> gut", "en": "that is good"}

    def load_dataset(name, language_pair, split):
        # recent versions of datasets refuse an id without the owner in front
        assert name == "wmt/wmt19"
        return [{"translation": pair} for pair in (kept, too_short, markup)]

    monkeypatch.setattr(data_preparation, "load_dataset", load_dataset)
    monkeypatch.chdir(tmp_path)

    data_preparation.create_training_dataset(use_full_dataset=False, subset_size=3)

    for name in ("train_pairs", "val_pairs"):
        pairs = json.loads((tmp_path / "data" / f"{name}.json").read_text())
        assert pairs == [{"src": kept["de"], "tgt": kept["en"]}]
