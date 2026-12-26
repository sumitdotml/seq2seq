"""
Word-level tokenizer
Create word-to-ID mappings and convert text to sequences
"""

import pickle
from collections import Counter


class SimpleTokenizer:
    """Simple word-level tokenizer for seq2seq.

    Splits on whitespace and lowercases, so punctuation stays attached to its word
    ("Hallo," becomes "hallo,", a different entry from "hallo").
    """

    def __init__(self):
        # keeping these first, so their IDs are the same in every vocabulary
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<START>": 2,
            "<END>": 3,
        }
        self.word2id = self.special_tokens.copy()
        self.id2word = {v: k for k, v in self.special_tokens.items()}
        self.vocab_size = len(self.special_tokens)

    def build_vocabulary(self, sentences, max_vocab_size=15000):
        """Build the vocabulary from the most frequent words.

        Args:
            sentences (list[str]): sentences to count words in.
            max_vocab_size (int): size limit, including the special tokens.

        Returns:
            int: final vocabulary size.
        """
        print(f"Building vocabulary (max size: {max_vocab_size})...")

        word_counter = Counter()
        for sentence in sentences:
            words = sentence.lower().split()
            word_counter.update(words)

        print(f"Found {len(word_counter)} unique words")

        most_common = word_counter.most_common(
            max_vocab_size - len(self.special_tokens)
        )

        current_id = len(self.special_tokens)
        for word, count in most_common:
            if word not in self.word2id:
                self.word2id[word] = current_id
                self.id2word[current_id] = word
                current_id += 1

        self.vocab_size = len(self.word2id)
        print(f"Final vocabulary size: {self.vocab_size}")
        print(f"Most common words: {[word for word, _ in most_common[:10]]}")

        return self.vocab_size

    def encode(self, sentence):
        """Convert a sentence to token IDs, with <UNK> for unknown words.

        Args:
            sentence (str): text to encode.

        Returns:
            list[int]: one token ID per word.
        """
        words = sentence.lower().split()
        token_ids = []

        for word in words:
            if word in self.word2id:
                token_ids.append(self.word2id[word])
            else:
                token_ids.append(self.word2id["<UNK>"])

        return token_ids

    def decode(self, token_ids):
        """Convert token IDs back to text, leaving out <PAD>, <START> and <END>.

        Args:
            token_ids (list[int]): token IDs to decode.

        Returns:
            str: the words joined with spaces.
        """
        words = []
        for token_id in token_ids:
            if token_id in self.id2word:
                word = self.id2word[token_id]
                if word not in [
                    "<PAD>",
                    "<START>",
                    "<END>",
                ]:
                    words.append(word)

        return " ".join(words)

    def encode_with_special_tokens(self, sentence, add_start=True, add_end=True):
        """Convert a sentence to token IDs framed by <START> and <END>.

        Args:
            sentence (str): text to encode.
            add_start (bool): whether to put <START> in front.
            add_end (bool): whether to put <END> at the end.

        Returns:
            list[int]: token IDs.
        """
        token_ids = self.encode(sentence)

        if add_start:
            token_ids = [self.word2id["<START>"]] + token_ids
        if add_end:
            token_ids = token_ids + [self.word2id["<END>"]]

        return token_ids

    def save(self, filepath):
        """Save the vocabulary as a pickle file.

        Args:
            filepath (str): where to save it.
        """
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "word2id": self.word2id,
                    "id2word": self.id2word,
                    "vocab_size": self.vocab_size,
                },
                f,
            )
        print(f"Tokenizer saved to {filepath}")

    def load(self, filepath):
        """Replace the vocabulary with one saved by `save`.

        Args:
            filepath (str): pickle file to load.
        """
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        self.word2id = data["word2id"]
        self.id2word = data["id2word"]
        self.vocab_size = data["vocab_size"]
        print(f"Tokenizer loaded from {filepath}")
