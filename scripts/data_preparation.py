"""
Step 1 & 2: Dataset Loading and Small Training Subset Creation
Load WMT19 and create manageable subset for seq2seq learning
"""

import json
import os
from collections import Counter

from datasets import load_dataset


def create_training_dataset(use_full_dataset=True, subset_size=50000):
    """Download WMT19 DE-EN, filter it and save it as JSON pairs under data/.

    Args:
        use_full_dataset (bool): whether to use all pairs instead of a subset.
        subset_size (int): number of training pairs to load for the subset.

    Returns:
        tuple[list[dict], list[dict]]: training and validation pairs.
    """

    if use_full_dataset:
        print("Loading FULL WMT19 DE-EN dataset...")
        train_dataset = load_dataset("wmt/wmt19", "de-en", split="train")
        val_dataset = load_dataset("wmt/wmt19", "de-en", split="validation")
    else:
        print(f"Loading {subset_size} examples from WMT19 DE-EN...")
        train_dataset = load_dataset("wmt/wmt19", "de-en", split=f"train[:{subset_size}]")
        val_dataset = load_dataset(
            "wmt/wmt19",
            "de-en",
            split="validation[:2000]",
        )

    print(f"Training examples: {len(train_dataset)}")
    print(f"Validation examples: {len(val_dataset)}")

    def extract_pairs(dataset, max_length=80, min_length=3):
        pairs = []
        processed = 0

        for example in dataset:
            german = example["translation"]["de"].strip()
            english = example["translation"]["en"].strip()

            german_words = len(german.split())
            english_words = len(english.split())

            # skipping sentences with markup-like characters (basic cleanup)
            if (
                min_length <= german_words <= max_length
                and min_length <= english_words <= max_length
                and german
                and english
                and not any(char in german + english for char in ["<", ">", "{", "}"])
            ):

                pairs.append(
                    {
                        "src": german,
                        "tgt": english,
                    }
                )

            processed += 1
            if processed % 100000 == 0:
                print(f"Processed {processed} examples, kept {len(pairs)}")

        return pairs

    train_pairs = extract_pairs(train_dataset)
    val_pairs = extract_pairs(val_dataset)

    print(
        f"After filtering (3-80 words): {len(train_pairs)} train, {len(val_pairs)} val"
    )

    os.makedirs("data", exist_ok=True)

    with open("data/train_pairs.json", "w", encoding="utf-8") as f:
        json.dump(train_pairs, f, indent=2, ensure_ascii=False)

    with open("data/val_pairs.json", "w", encoding="utf-8") as f:
        json.dump(val_pairs, f, indent=2, ensure_ascii=False)

    print("Saved to data/train_pairs.json and data/val_pairs.json")

    print("\nSample training pairs:")
    for i, pair in enumerate(train_pairs[:3]):
        print(f"\n--- Pair {i+1} ---")
        print(f"SRC: {pair['src']}")
        print(f"TGT: {pair['tgt']}")

    print("\nVocabulary Analysis:")

    src_words = set()
    tgt_words = set()
    src_counter = Counter()
    tgt_counter = Counter()

    for pair in train_pairs:
        src_tokens = pair["src"].lower().split()
        tgt_tokens = pair["tgt"].lower().split()

        src_words.update(src_tokens)
        tgt_words.update(tgt_tokens)
        src_counter.update(src_tokens)
        tgt_counter.update(tgt_tokens)

    print(f"German vocabulary size: {len(src_words)} unique words")
    print(f"English vocabulary size: {len(tgt_words)} unique words")
    print(f"\nMost common German words: {src_counter.most_common(10)}")
    print(f"Most common English words: {tgt_counter.most_common(10)}")

    return train_pairs, val_pairs


if __name__ == "__main__":
    # using a subset, since the full dataset might kill your RAM just like it killed
    # my mac mini lol. if you have confidence in your computer, you could set
    # use_full_dataset=True
    train_pairs, val_pairs = create_training_dataset(
        use_full_dataset=False,
        subset_size=2_000_000,
    )

    print("\nNext Steps:")
    print("1. Full WMT19 dataset processed and saved")
    print("2. Vocabulary analyzed")
    print("3. Build tokenizer with larger vocabulary")
    print("4. Update training configuration for larger dataset")
