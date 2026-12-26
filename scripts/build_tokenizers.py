#!/usr/bin/env python3
"""
Step 3: Vocabulary Building
Build the German and English tokenizers from the prepared training pairs
"""

import json
import os

from src.data.tokenization import SimpleTokenizer


def create_tokenizers():
    """Create tokenizers for German and English"""

    # Load our prepared data
    with open("data/train_pairs.json", "r", encoding="utf-8") as f:
        train_pairs = json.load(f)

    print(f"Loaded {len(train_pairs)} training pairs")

    # Extract all sentences
    german_sentences = [pair["src"] for pair in train_pairs]
    english_sentences = [pair["tgt"] for pair in train_pairs]

    # Creating tokenizers with larger vocabularies for full dataset
    print("\nCreating German tokenizer...")
    german_tokenizer = SimpleTokenizer()
    german_vocab_size = german_tokenizer.build_vocabulary(
        german_sentences, max_vocab_size=30000
    )

    print("\nCreating English tokenizer...")
    english_tokenizer = SimpleTokenizer()
    english_vocab_size = english_tokenizer.build_vocabulary(
        english_sentences, max_vocab_size=25000
    )

    # Save tokenizers
    os.makedirs("data", exist_ok=True)
    german_tokenizer.save("data/german_tokenizer.pkl")
    english_tokenizer.save("data/english_tokenizer.pkl")

    # Test tokenization
    print("\nTesting tokenization:")
    test_german = train_pairs[0]["src"]
    test_english = train_pairs[0]["tgt"]

    print(f"\nOriginal German: {test_german}")
    german_ids = german_tokenizer.encode_with_special_tokens(test_german)
    print(f"Token IDs: {german_ids}")
    print(f"Decoded: {german_tokenizer.decode(german_ids)}")

    print(f"\nOriginal English: {test_english}")
    english_ids = english_tokenizer.encode_with_special_tokens(test_english)
    print(f"Token IDs: {english_ids}")
    print(f"Decoded: {english_tokenizer.decode(english_ids)}")

    return german_tokenizer, english_tokenizer, german_vocab_size, english_vocab_size


if __name__ == "__main__":
    german_tokenizer, english_tokenizer, de_vocab_size, en_vocab_size = (
        create_tokenizers()
    )

    print("\nTokenization Complete!")
    print(f"German vocab size: {de_vocab_size}")
    print(f"English vocab size: {en_vocab_size}")
    print("\nNext Steps:")
    print("1. Tokenizers created and saved")
    print("2. Convert dataset to tensors")
    print("3. Create PyTorch DataLoader")
    print("4. Setup model training!")
