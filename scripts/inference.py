"""
Inference script for seq2seq German-English translation
Load trained model and generate translations for input German sentences
"""

import torch

from src.data.tokenization import SimpleTokenizer
from src.models import Decoder, Encoder, Seq2Seq


class Config:
    """Model sizes for checkpoints that do not store them, like the released one."""

    EMBED_SIZE = 256
    HIDDEN_SIZE = 512
    NUM_LAYERS = 2
    DROPOUT = 0.3


class Seq2SeqTranslator:
    """Loads a trained model with its tokenizers and translates German to English.

    Args:
        model_path (str): checkpoint file.
        device (torch.device): device to run on. Picks CUDA, then MPS, then CPU if
            not given.
    """

    def __init__(self, model_path="checkpoints/best_model.pt", device=None):
        if device is None:
            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu"
            )
        else:
            self.device = device

        print(f"Using device: {self.device}")

        self.german_tokenizer = SimpleTokenizer()
        self.english_tokenizer = SimpleTokenizer()

        print("Loading tokenizers...")
        self.german_tokenizer.load("data/german_tokenizer.pkl")
        self.english_tokenizer.load("data/english_tokenizer.pkl")

        print(f"Loading model from {model_path}...")
        self.load_model(model_path)

    def load_model(self, model_path):
        """Build the model and load the trained weights.

        Args:
            model_path (str): checkpoint file.
        """
        checkpoint = torch.load(
            model_path, map_location=self.device, weights_only=False
        )

        config = checkpoint.get("config")
        if isinstance(config, dict):
            embed_size = config["embed_size"]
            hidden_size = config["hidden_size"]
            num_layers = config["num_layers"]
            dropout = config["dropout"]
        else:
            embed_size = Config.EMBED_SIZE
            hidden_size = Config.HIDDEN_SIZE
            num_layers = Config.NUM_LAYERS
            dropout = Config.DROPOUT

        src_vocab_size = self.german_tokenizer.vocab_size
        tgt_vocab_size = self.english_tokenizer.vocab_size

        print(
            f"Model config: embed={embed_size}, hidden={hidden_size}, "
            f"layers={num_layers}"
        )
        print(f"Vocabularies: German={src_vocab_size}, English={tgt_vocab_size}")

        encoder = Encoder(src_vocab_size, embed_size, hidden_size, num_layers, dropout)
        decoder = Decoder(tgt_vocab_size, embed_size, hidden_size, num_layers, dropout)
        self.model = Seq2Seq(encoder, decoder, self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        print("Model loaded successfully!")

    def translate(self, german_sentence, max_length=50, verbose=False):
        """Translate a German sentence to English.

        Args:
            german_sentence (str): German text.
            max_length (int): maximum number of tokens to generate.
            verbose (bool): whether to print the token IDs along the way.

        Returns:
            str: English translation.
        """
        if verbose:
            print(f"\nInput: {german_sentence}")

        src_tokens = self.german_tokenizer.encode_with_special_tokens(
            german_sentence, add_start=False, add_end=True
        )

        if verbose:
            print(f"German tokens: {src_tokens}")
            print(f"German decoded: {self.german_tokenizer.decode(src_tokens)}")

        src_tensor = (
            torch.tensor(src_tokens, dtype=torch.long).unsqueeze(0).to(self.device)
        )

        with torch.no_grad():
            generated_ids = self.model.generate(
                src_tensor,
                start_token=self.english_tokenizer.word2id["<START>"],
                end_token=self.english_tokenizer.word2id["<END>"],
                max_length=max_length,
            )

        generated_tokens = generated_ids[0].cpu().tolist()

        if verbose:
            print(f"Generated tokens: {generated_tokens}")

        translation = self.english_tokenizer.decode(generated_tokens)

        if verbose:
            print(f"Translation: {translation}")

        return translation

    def translate_batch(self, german_sentences, max_length=50):
        """Translate German sentences one after the other.

        Args:
            german_sentences (list[str]): German texts.
            max_length (int): maximum number of tokens per translation.

        Returns:
            list[str]: English translations.
        """
        translations = []
        for sentence in german_sentences:
            translation = self.translate(sentence, max_length)
            translations.append(translation)
        return translations


def demo_translation():
    """Translate a few sample German sentences.

    Returns:
        Seq2SeqTranslator: the loaded translator.
    """
    print("=" * 60)
    print("Seq2Seq German-English Translation Demo")
    print("=" * 60)

    translator = Seq2SeqTranslator()

    test_sentences = [
        "Hallo, wie geht es dir?",
        "Ich liebe Deutschland.",
        "Das Wetter ist heute schön.",
        "Können Sie mir helfen?",
        "Wo ist der Bahnhof?",
        "Ich bin Student.",
        "Das ist ein gutes Buch.",
        "Wir gehen ins Kino.",
    ]

    print("\nTranslating sample sentences:")
    print("-" * 40)

    for i, german_text in enumerate(test_sentences, 1):
        print(f"{i}. German: {german_text}")
        translation = translator.translate(german_text, verbose=False)
        print(f"   English: {translation}")
        print()

    return translator


def interactive_mode():
    """Translate typed sentences until the user quits."""
    print("\n" + "=" * 60)
    print("Interactive Translation Mode")
    print("Enter German sentences to translate (type 'quit' to exit)")
    print("=" * 60)

    translator = Seq2SeqTranslator()

    while True:
        try:
            german_input = input("\nGerman: ").strip()

            if german_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break

            if not german_input:
                continue

            translation = translator.translate(german_input, verbose=True)
            print(f"English: {translation}")

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Seq2Seq German-English Translation")
    parser.add_argument(
        "--interactive", "-i", action="store_true", help="Run in interactive mode"
    )
    parser.add_argument(
        "--sentence", "-s", type=str, help="Translate a single German sentence"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Show tokenization details"
    )

    args = parser.parse_args()

    if args.sentence:
        translator = Seq2SeqTranslator()
        translation = translator.translate(args.sentence, verbose=args.verbose)
        print(f"German: {args.sentence}")
        print(f"English: {translation}")
    elif args.interactive:
        interactive_mode()
    else:
        demo_translation()
