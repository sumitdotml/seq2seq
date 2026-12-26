import torch
import torch.nn as nn

from src.models import Seq2Seq

START, END = 2, 3


class ScriptedDecoder(nn.Module):
    """Predicts a fixed list of tokens per sentence, whatever it is fed."""

    def __init__(self, script):
        super().__init__()
        self.script = torch.tensor(script)
        self.step = 0

    def forward(self, input, hidden, cell_state):
        logits = nn.functional.one_hot(self.script[:, self.step], num_classes=8)
        self.step += 1
        return logits, hidden, cell_state


def generate(script, max_length=50):
    def encoder(src):
        return torch.zeros(1, len(script), 1), torch.zeros(1, len(script), 1)

    model = Seq2Seq(encoder, ScriptedDecoder(script), torch.device("cpu"))
    src = torch.zeros(len(script), 1, dtype=torch.long)
    return model.generate(src, START, END, max_length).tolist()


def test_a_finished_sentence_stays_finished_while_the_batch_goes_on():
    script = [[5, END, 6, 7, 6], [5, 6, 7, END, 6]]

    assert generate(script, max_length=5) == [[5, END, END, END], [5, 6, 7, END]]


def test_generation_stops_at_max_length_without_an_end_token():
    assert generate([[5, 6, 7, 5, 6]], max_length=3) == [[5, 6, 7]]
