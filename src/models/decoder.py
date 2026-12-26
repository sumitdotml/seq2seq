import torch
import torch.nn as nn


class Decoder(nn.Module):
    """LSTM that predicts the target sentence one token at a time.

    Args:
        tgt_vocab_size (int): number of tokens in the target vocabulary.
        embed_size (int): size of each token embedding.
        hidden_size (int): size of the LSTM states, same as in the encoder.
        num_layers (int): number of stacked LSTM layers, same as in the encoder.
        dropout (float): dropout between LSTM layers.
    """

    def __init__(
        self,
        tgt_vocab_size: int,
        embed_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=tgt_vocab_size, embedding_dim=embed_size
        )

        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        self.output_projection = nn.Linear(
            in_features=hidden_size, out_features=tgt_vocab_size
        )

    def forward(
        self, input: torch.Tensor, hidden: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one decoding step.

        During training the input is the correct previous target token (teacher
        forcing). During inference it is the token predicted in the previous step.

        Args:
            input (torch.Tensor): one token ID per example, shape [batch_size].
                With batch_size=3, [9, 12, 5] means example 1 gets token 9,
                example 2 gets token 12 and example 3 gets token 5.
            hidden (torch.Tensor): previous hidden state,
                [num_layers, batch_size, hidden_size].
            cell_state (torch.Tensor): previous cell state, same shape as hidden.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: logits for the next
            token [batch_size, tgt_vocab_size], then the new hidden and cell states.
        """
        # adding a sequence dimension of 1, since the LSTM expects
        # [batch_size, seq_len] and I process one token at a time
        input = input.unsqueeze(1)

        # [batch_size, 1] -> [batch_size, 1, embed_size]
        embedded_input = self.embedding(input)

        # output: [batch_size, 1, hidden_size]
        output, (hidden, cell_state) = self.lstm(embedded_input, (hidden, cell_state))

        # [batch_size, 1, hidden_size] -> [batch_size, hidden_size]
        output_squeezed = output.squeeze(1)

        # [batch_size, hidden_size] -> [batch_size, tgt_vocab_size]
        projection = self.output_projection(output_squeezed)

        return projection, hidden, cell_state
