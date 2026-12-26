import torch
import torch.nn as nn

from .decoder import Decoder
from .encoder import Encoder


class Seq2Seq(nn.Module):
    """Encoder-decoder that translates a source sentence into a target sentence.

    Args:
        encoder (Encoder): turns the source sentence into its final states.
        decoder (Decoder): predicts the target tokens starting from those states.
        device (torch.device): device the decoding runs on.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict every target token from the correct tokens before it.

        Args:
            src (torch.Tensor): source token IDs, [batch_size, src_seq_len].
            tgt (torch.Tensor): target token IDs with <START> and <END>,
                [batch_size, tgt_seq_len].

        Returns:
            tuple[torch.Tensor, torch.Tensor]: logits
            [batch_size, tgt_seq_len-1, tgt_vocab_size] and the token IDs they
            should predict [batch_size, tgt_seq_len-1].
        """
        hidden_state, cell_state = self.encoder(src)
        hidden_state, cell_state = hidden_state.to(self.device), cell_state.to(
            self.device
        )

        # shifting the target by one, so each step sees the correct previous token
        # (teacher forcing). for [<START>, "Hola", "mundo", <END>]:
        # - decoder input: [<START>, "Hola", "mundo"] (all but last)
        # - expected output: ["Hola", "mundo", <END>] (all but first)
        decoder_input = tgt[:, :-1].to(self.device)
        expected_output = tgt[:, 1:].to(self.device)

        decoder_projections = []

        for i in range(decoder_input.shape[1]):
            current_input = decoder_input[:, i]
            projection, decoder_hidden, decoder_cell_state = self.decoder(
                current_input, hidden_state, cell_state
            )
            decoder_projections.append(projection)
            hidden_state, cell_state = decoder_hidden, decoder_cell_state

        # [batch_size, tgt_seq_len-1, tgt_vocab_size]
        predictions = torch.stack(decoder_projections, dim=1)

        return predictions, expected_output

    def generate(
        self, src: torch.Tensor, start_token: int, end_token: int, max_length: int = 50
    ) -> torch.Tensor:
        """Translate greedily, feeding each predicted token back in.

        Stops once every sentence in the batch has predicted the end token, or at
        max_length. Sentences that finish early are filled up with the end token.

        Args:
            src (torch.Tensor): source token IDs, [batch_size, src_seq_len].
            start_token (int): token ID for <START>.
            end_token (int): token ID for <END>.
            max_length (int): maximum number of tokens to generate.

        Returns:
            torch.Tensor: generated token IDs, [batch_size, generated_len].
        """
        hidden_state, cell_state = self.encoder(src)
        hidden_state, cell_state = hidden_state.to(self.device), cell_state.to(
            self.device
        )

        # [batch_size]
        current_input = torch.full(
            size=(src.shape[0],), fill_value=start_token, device=self.device
        )

        generated_sequences = []
        finished = torch.zeros(src.shape[0], dtype=torch.bool, device=self.device)

        for _ in range(max_length):
            projection, decoder_hidden, decoder_cell_state = self.decoder(
                current_input, hidden_state, cell_state
            )
            predicted_token = torch.argmax(projection, dim=-1)
            # keeping finished examples at <END> while the others go on
            predicted_token = predicted_token.masked_fill(finished, end_token)
            finished = finished | (predicted_token == end_token)
            generated_sequences.append(predicted_token)

            if torch.all(finished):
                break

            hidden_state, cell_state = decoder_hidden, decoder_cell_state
            current_input = predicted_token

        predictions = torch.stack(generated_sequences, dim=1)
        return predictions
