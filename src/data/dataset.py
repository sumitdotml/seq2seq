"""
Step 4: PyTorch Dataset & DataLoader
Convert tokenized text pairs to padded tensor batches for efficient training
"""

import json

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .tokenization import SimpleTokenizer


class TranslationDataset(Dataset):
    """PyTorch Dataset for German-English translation pairs.

    Args:
        pairs_file (str): JSON file with [{'src': german, 'tgt': english}, ...].
        german_tokenizer_file (str): pickle file with the German tokenizer.
        english_tokenizer_file (str): pickle file with the English tokenizer.
    """

    def __init__(self, pairs_file, german_tokenizer_file, english_tokenizer_file):
        with open(pairs_file, "r", encoding="utf-8") as f:
            self.pairs = json.load(f)

        self.german_tokenizer = self._load_tokenizer(german_tokenizer_file)
        self.english_tokenizer = self._load_tokenizer(english_tokenizer_file)

        print(f"Loaded {len(self.pairs)} sentence pairs")
        print(f"German vocab size: {self.german_tokenizer.vocab_size}")
        print(f"English vocab size: {self.english_tokenizer.vocab_size}")

    def _load_tokenizer(self, filepath):
        tokenizer = SimpleTokenizer()
        tokenizer.load(filepath)
        return tokenizer

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        """Return one training example as token IDs.

        Args:
            idx (int): position of the sentence pair.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: German IDs without special tokens,
            and English IDs with <START> and <END>.
        """
        pair = self.pairs[idx]
        german_sentence = pair["src"]
        english_sentence = pair["tgt"]

        src_tokens = self.german_tokenizer.encode(german_sentence)

        tgt_tokens = self.english_tokenizer.encode_with_special_tokens(
            english_sentence, add_start=True, add_end=True
        )

        src_tensor = torch.tensor(src_tokens, dtype=torch.long)
        tgt_tensor = torch.tensor(tgt_tokens, dtype=torch.long)

        return src_tensor, tgt_tensor

    def get_vocab_sizes(self):
        """Return the German and English vocabulary sizes.

        Returns:
            tuple[int, int]: German size, English size.
        """
        return self.german_tokenizer.vocab_size, self.english_tokenizer.vocab_size

    def get_tokenizers(self):
        """Return the German and English tokenizers.

        Returns:
            tuple[SimpleTokenizer, SimpleTokenizer]: German, English.
        """
        return self.german_tokenizer, self.english_tokenizer


def collate_batch(batch):
    """Pad the sentences of a batch to the same length.

    Args:
        batch (list[tuple[torch.Tensor, torch.Tensor]]): source and target IDs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: padded source IDs
        [batch_size, max_src_len] and padded target IDs [batch_size, max_tgt_len].
    """
    src_sequences = [item[0] for item in batch]
    tgt_sequences = [item[1] for item in batch]

    src_batch = pad_sequence(
        src_sequences, batch_first=True, padding_value=0
    )  # 0 = <PAD>
    tgt_batch = pad_sequence(
        tgt_sequences, batch_first=True, padding_value=0
    )  # 0 = <PAD>

    return src_batch, tgt_batch


def create_dataloaders(
    train_pairs_file,
    val_pairs_file,
    german_tokenizer_file,
    english_tokenizer_file,
    batch_size=32,
    num_workers=0,
):
    """Create the training and validation DataLoaders.

    Args:
        train_pairs_file (str): training sentence pairs JSON.
        val_pairs_file (str): validation sentence pairs JSON.
        german_tokenizer_file (str): German tokenizer pickle file.
        english_tokenizer_file (str): English tokenizer pickle file.
        batch_size (int): number of sentence pairs per batch.
        num_workers (int): number of worker processes for data loading.

    Returns:
        tuple: train_loader, val_loader, (german_vocab_size, english_vocab_size)
        and (german_tokenizer, english_tokenizer).
    """

    print("Creating datasets...")

    train_dataset = TranslationDataset(
        train_pairs_file, german_tokenizer_file, english_tokenizer_file
    )

    val_dataset = TranslationDataset(
        val_pairs_file, german_tokenizer_file, english_tokenizer_file
    )

    vocab_sizes = train_dataset.get_vocab_sizes()
    tokenizers = train_dataset.get_tokenizers()

    print(f"Training dataset: {len(train_dataset)} pairs")
    print(f"Validation dataset: {len(val_dataset)} pairs")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Batch size: {batch_size}")

    return train_loader, val_loader, vocab_sizes, tokenizers


def test_dataloader():
    """Test the DataLoader with a small batch"""

    print("Testing DataLoader...")

    # Create DataLoaders
    train_loader, val_loader, vocab_sizes, tokenizers = create_dataloaders(
        "data/train_pairs.json",
        "data/val_pairs.json",
        "data/german_tokenizer.pkl",
        "data/english_tokenizer.pkl",
        batch_size=4,  # Small batch for testing
        num_workers=0,
    )

    german_tokenizer, english_tokenizer = tokenizers

    # Get first batch
    src_batch, tgt_batch = next(iter(train_loader))

    print("\nBatch shapes:")
    print(f"Source batch: {src_batch.shape}")  # [batch_size, max_src_len]
    print(f"Target batch: {tgt_batch.shape}")  # [batch_size, max_tgt_len]

    print("\nFirst example in batch:")
    print(f"German tokens: {src_batch[0].tolist()}")
    print(f"English tokens: {tgt_batch[0].tolist()}")

    # Decode back to text
    german_text = german_tokenizer.decode(src_batch[0].tolist())
    english_text = english_tokenizer.decode(tgt_batch[0].tolist())

    print("\nDecoded text:")
    print(f"German: {german_text}")
    print(f"English: {english_text}")

    return train_loader, val_loader, vocab_sizes, tokenizers


if __name__ == "__main__":
    # Test the DataLoader
    train_loader, val_loader, vocab_sizes, tokenizers = test_dataloader()

    print("\nDataLoader creation successful!")
    print(f"German vocab size: {vocab_sizes[0]}")
    print(f"English vocab size: {vocab_sizes[1]}")
    print("\nNext Steps:")
    print("1. DataLoader created and tested")
    print("2. Setup model hyperparameters")
    print("3. Initialize seq2seq model")
    print("4. Start training!")
