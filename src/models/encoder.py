import torch
import torch.nn as nn


class Encoder(nn.Module):
    """LSTM that reads the source sentence and returns its final states.

    Args:
        src_vocab_size (int): number of tokens in the source vocabulary.
        embed_size (int): size of each token embedding.
        hidden_size (int): size of the LSTM hidden and cell states.
        num_layers (int): number of stacked LSTM layers.
        dropout (float): dropout on the embeddings and between LSTM layers.
    """

    def __init__(
        self,
        src_vocab_size: int,
        embed_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=src_vocab_size, embedding_dim=embed_size
        )

        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of source sentences.

        Args:
            x (torch.Tensor): token IDs, shape [batch_size, seq_len].

        Returns:
            tuple[torch.Tensor, torch.Tensor]: final hidden and cell states, each
            [num_layers, batch_size, hidden_size].
        """
        # [batch_size, seq_len] -> [batch_size, seq_len, embed_size]
        x_embedded = self.dropout(self.embedding(x))

        # dropping the per-step outputs, since the decoder only starts from the
        # final states
        _, (hidden_state, cell_state) = self.lstm(x_embedded)

        return hidden_state, cell_state


if __name__ == "__main__":
    encoder = Encoder(
        src_vocab_size=10, embed_size=5, hidden_size=3, num_layers=10, dropout=0.1
    )
    x = torch.randint(0, 10, (2, 5))
    hidden_state, cell_state = encoder(x)
    print(f"hidden_state.shape: {hidden_state.shape}")
    print(f"cell_state.shape: {cell_state.shape}")
