import pytest
import requests

from scripts import download_pretrained


class CutOffResponse:
    headers = {"content-length": "100"}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield b"only the first bytes"
        raise requests.ConnectionError("cut off")


def test_a_cut_off_download_does_not_look_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: CutOffResponse())
    path = tmp_path / "checkpoints" / "best_model.pt"

    with pytest.raises(requests.ConnectionError):
        download_pretrained.download_file("https://example.com/model", path)

    assert not path.exists()


def test_a_complete_download_ends_up_at_the_requested_path(tmp_path, monkeypatch):
    class CompleteResponse(CutOffResponse):
        def iter_content(self, chunk_size):
            yield b"all "
            yield b"bytes"

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: CompleteResponse())
    path = tmp_path / "checkpoints" / "best_model.pt"

    download_pretrained.download_file("https://example.com/model", path)

    assert path.read_bytes() == b"all bytes"
    assert list(path.parent.iterdir()) == [path]
