import torch

from src.models import Decoder, Encoder, Seq2Seq

START, END = 2, 3


def test_encoder_returns_one_final_state_per_layer_and_sentence():
    encoder = Encoder(10, embed_size=5, hidden_size=3, num_layers=2, dropout=0.1)

    hidden_state, cell_state = encoder(torch.randint(0, 10, (4, 6)))

    assert hidden_state.shape == cell_state.shape == (2, 4, 3)


def test_each_step_sees_the_true_previous_token_and_predicts_the_next_one():
    encoder, decoder = Encoder(10, 5, 3, 2, 0.0), Decoder(10, 5, 3, 2, 0.0)
    model = Seq2Seq(encoder, decoder, torch.device("cpu"))
    src = torch.tensor([[4, 5, 6], [7, 8, 9]])
    tgt = torch.tensor([[START, 4, 5, END], [START, 6, 7, END]])

    predictions, expected_output = model(src, tgt)

    # running the decoder LSTM over the whole shifted target in one go
    decoder_input = decoder.embedding(tgt[:, :-1])
    output, _ = decoder.lstm(decoder_input, encoder(src))
    torch.testing.assert_close(predictions, decoder.output_projection(output))
    assert expected_output.tolist() == [[4, 5, END], [6, 7, END]]
