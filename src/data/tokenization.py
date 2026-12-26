#!/usr/bin/env python3
"""
Word-level tokenizer
Create word-to-ID mappings and convert text to sequences
"""

import pickle
from collections import Counter


class SimpleTokenizer:
    """Simple word-level tokenizer for seq2seq"""

    def __init__(self):
        # Special tokens (these MUST be first for consistent IDs)
        self.special_tokens = {
            "<PAD>": 0,  # Padding token
            "<UNK>": 1,  # Unknown word
            "<START>": 2,  # Sequence start
            "<END>": 3,  # Sequence end
        }
        self.word2id = self.special_tokens.copy()
        self.id2word = {v: k for k, v in self.special_tokens.items()}
        self.vocab_size = len(self.special_tokens)

    def build_vocabulary(self, sentences, max_vocab_size=15000):
        """Build vocabulary from list of sentences"""
        print(f"Building vocabulary (max size: {max_vocab_size})...")

        # Count word frequencies
        word_counter = Counter()
        for sentence in sentences:
            words = sentence.lower().split()  # Simple word tokenization
            word_counter.update(words)

        print(f"Found {len(word_counter)} unique words")

        # Add most frequent words to vocabulary (excluding special tokens)
        most_common = word_counter.most_common(
            max_vocab_size - len(self.special_tokens)
        )

        current_id = len(self.special_tokens)
        for word, count in most_common:
            if word not in self.word2id:  # Skip if already exists
                self.word2id[word] = current_id
                self.id2word[current_id] = word
                current_id += 1

        self.vocab_size = len(self.word2id)
        print(f"Final vocabulary size: {self.vocab_size}")
        print(f"Most common words: {[word for word, _ in most_common[:10]]}")

        return self.vocab_size

    def encode(self, sentence):
        """Convert sentence to list of token IDs"""
        words = sentence.lower().split()
        token_ids = []

        for word in words:
            if word in self.word2id:
                token_ids.append(self.word2id[word])
            else:
                token_ids.append(self.word2id["<UNK>"])  # Unknown word

        return token_ids

    def decode(self, token_ids):
        """Convert list of token IDs back to sentence"""
        words = []
        for token_id in token_ids:
            if token_id in self.id2word:
                word = self.id2word[token_id]
                if word not in [
                    "<PAD>",
                    "<START>",
                    "<END>",
                ]:  # Skip special tokens in output
                    words.append(word)

        return " ".join(words)

    def encode_with_special_tokens(self, sentence, add_start=True, add_end=True):
        """Encode sentence with <START> and <END> tokens"""
        token_ids = self.encode(sentence)

        if add_start:
            token_ids = [self.word2id["<START>"]] + token_ids
        if add_end:
            token_ids = token_ids + [self.word2id["<END>"]]

        return token_ids

    def save(self, filepath):
        """Save tokenizer to file"""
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
        """Load tokenizer from file"""
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        self.word2id = data["word2id"]
        self.id2word = data["id2word"]
        self.vocab_size = data["vocab_size"]
        print(f"Tokenizer loaded from {filepath}")
