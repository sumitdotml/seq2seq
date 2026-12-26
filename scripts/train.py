"""
Step 5: Model Training Setup
Configure hyperparameters, initialize model, and start training loop
"""

import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

from src.models import Encoder, Decoder, Seq2Seq
from src.data import create_dataloaders
from src.utils import LossVisualizer


class Config:
    """Training configuration and hyperparameters."""

    TRAIN_PAIRS = "data/train_pairs.json"
    VAL_PAIRS = "data/val_pairs.json"
    GERMAN_TOKENIZER = "data/german_tokenizer.pkl"
    ENGLISH_TOKENIZER = "data/english_tokenizer.pkl"

    EMBED_SIZE = 256
    HIDDEN_SIZE = 512
    NUM_LAYERS = 2
    DROPOUT = 0.3

    # choosing these for the 2M-pair dataset: a larger batch for efficiency, fewer
    # epochs since there is more data, and a lower learning rate for stability
    BATCH_SIZE = 64
    NUM_EPOCHS = 5
    LEARNING_RATE = 0.0003

    DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    CLIP_GRAD = 1.0
    SAVE_EVERY = 2  # epochs between the numbered checkpoints

    MODEL_SAVE_DIR = "checkpoints"


def initialize_model(config, vocab_sizes):
    """Build the seq2seq model on the configured device.

    Args:
        config (Config): model sizes and device.
        vocab_sizes (tuple[int, int]): German and English vocabulary sizes.

    Returns:
        Seq2Seq: model with random weights.
    """

    german_vocab_size, english_vocab_size = vocab_sizes

    print("Initializing model components...")
    print(f"German vocabulary: {german_vocab_size}")
    print(f"English vocabulary: {english_vocab_size}")
    print(f"Embed size: {config.EMBED_SIZE}")
    print(f"Hidden size: {config.HIDDEN_SIZE}")
    print(f"Num layers: {config.NUM_LAYERS}")
    print(f"Dropout: {config.DROPOUT}")

    encoder = Encoder(
        src_vocab_size=german_vocab_size,
        embed_size=config.EMBED_SIZE,
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
    )

    decoder = Decoder(
        tgt_vocab_size=english_vocab_size,
        embed_size=config.EMBED_SIZE,
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
    )

    model = Seq2Seq(encoder, decoder, config.DEVICE)

    model = model.to(config.DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model moved to: {config.DEVICE}")

    return model


def initialize_training(model, config):
    """Build the loss function, optimizer and learning rate scheduler.

    Args:
        model (nn.Module): model to optimize.
        config (Config): holds the learning rate.

    Returns:
        tuple: criterion, optimizer and scheduler.
    """

    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 0 = <PAD> token

    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    scheduler = StepLR(optimizer, step_size=3, gamma=0.5)

    print(f"Loss function: CrossEntropyLoss (ignoring padding)")
    print(f"Optimizer: Adam (lr={config.LEARNING_RATE})")
    print(f"Scheduler: StepLR (step_size=3, gamma=0.5)")

    return criterion, optimizer, scheduler


def train_epoch(model, train_loader, criterion, optimizer, config, epoch):
    """Train for one epoch.

    Args:
        model (Seq2Seq): model to update.
        train_loader (DataLoader): batches of source and target IDs.
        criterion (nn.Module): loss function.
        optimizer (optim.Optimizer): optimizer for the model.
        config (Config): device, gradient clipping and epoch count.
        epoch (int): epoch index, starting at 0.

    Returns:
        float: average of the batch losses.
    """

    model.train()
    total_loss = 0
    num_batches = len(train_loader)

    print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
    print("-" * 50)

    for batch_idx, (src_batch, tgt_batch) in enumerate(train_loader):
        src_batch = src_batch.to(config.DEVICE)  # [batch_size, src_seq_len]
        tgt_batch = tgt_batch.to(config.DEVICE)  # [batch_size, tgt_seq_len]

        # predictions: [batch_size, tgt_seq_len-1, english_vocab_size]
        # expected_output: [batch_size, tgt_seq_len-1]
        predictions, expected_output = model(src_batch, tgt_batch)

        predictions_flat = predictions.reshape(
            -1, predictions.size(-1)
        )  # [batch*seq, vocab]
        expected_flat = expected_output.reshape(-1)  # [batch*seq]

        loss = criterion(predictions_flat, expected_flat)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), config.CLIP_GRAD)

        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 100 == 0:
            avg_loss = total_loss / (batch_idx + 1)
            print(
                f"Batch {batch_idx+1}/{num_batches}, Loss: {loss.item():.4f}, "
                f"Avg Loss: {avg_loss:.4f}"
            )

    avg_epoch_loss = total_loss / num_batches
    print(f"Epoch {epoch+1} completed. Average Loss: {avg_epoch_loss:.4f}")

    return avg_epoch_loss


def validate(model, val_loader, criterion, config):
    """Measure the loss on the validation set.

    Args:
        model (Seq2Seq): model to check.
        val_loader (DataLoader): batches of source and target IDs.
        criterion (nn.Module): loss function.
        config (Config): holds the device.

    Returns:
        float: average of the batch losses.
    """

    model.eval()
    total_loss = 0
    num_batches = len(val_loader)

    with torch.no_grad():
        for src_batch, tgt_batch in val_loader:
            src_batch = src_batch.to(config.DEVICE)
            tgt_batch = tgt_batch.to(config.DEVICE)

            predictions, expected_output = model(src_batch, tgt_batch)

            predictions_flat = predictions.reshape(-1, predictions.size(-1))
            expected_flat = expected_output.reshape(-1)

            loss = criterion(predictions_flat, expected_flat)
            total_loss += loss.item()

    avg_val_loss = total_loss / num_batches
    print(f"Validation Loss: {avg_val_loss:.4f}")

    return avg_val_loss


def save_checkpoint(path, epoch, model, optimizer, val_loss, config, vocab_sizes):
    """Save the training state together with the sizes needed to rebuild the model.

    Args:
        path (str): where to save the checkpoint.
        epoch (int): epoch index, starting at 0.
        model (Seq2Seq): model to save.
        optimizer (optim.Optimizer): optimizer to save.
        val_loss (float): validation loss after this epoch.
        config (Config): model sizes.
        vocab_sizes (tuple[int, int]): German and English vocabulary sizes.
    """

    german_vocab_size, english_vocab_size = vocab_sizes
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            # saving plain values because pickling a Config object drops its
            # class attributes, and the sizes with them
            "config": {
                "src_vocab_size": german_vocab_size,
                "tgt_vocab_size": english_vocab_size,
                "embed_size": config.EMBED_SIZE,
                "hidden_size": config.HIDDEN_SIZE,
                "num_layers": config.NUM_LAYERS,
                "dropout": config.DROPOUT,
            },
        },
        path,
    )


def main():
    """Train the model, saving checkpoints and loss plots along the way."""

    config = Config()

    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)

    print("=" * 60)
    print("SEQ2SEQ TRANSLATION MODEL TRAINING")
    print("=" * 60)

    print("\n1. Loading data...")
    train_loader, val_loader, vocab_sizes, tokenizers = create_dataloaders(
        config.TRAIN_PAIRS,
        config.VAL_PAIRS,
        config.GERMAN_TOKENIZER,
        config.ENGLISH_TOKENIZER,
        batch_size=config.BATCH_SIZE,
        num_workers=0,
    )

    print("\n2. Initializing model...")
    model = initialize_model(config, vocab_sizes)

    print("\n3. Setting up training...")
    criterion, optimizer, scheduler = initialize_training(model, config)

    print("\n4. Initializing visualization...")
    visualizer = LossVisualizer(save_dir="training_plots")

    print("\n5. Starting training...")
    best_val_loss = float("inf")

    for epoch in range(config.NUM_EPOCHS):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, config, epoch
        )

        val_loss = validate(model, val_loader, criterion, config)

        visualizer.update(epoch, train_loss, val_loss)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        print(f"Learning rate: {current_lr:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                f"{config.MODEL_SAVE_DIR}/best_model.pt",
                epoch,
                model,
                optimizer,
                val_loss,
                config,
                vocab_sizes,
            )
            print(f"New best model saved! (val_loss: {val_loss:.4f})")

        if (epoch + 1) % config.SAVE_EVERY == 0:
            save_checkpoint(
                f"{config.MODEL_SAVE_DIR}/checkpoint_epoch_{epoch+1}.pt",
                epoch,
                model,
                optimizer,
                val_loss,
                config,
                vocab_sizes,
            )
            print(f"Checkpoint saved for epoch {epoch+1}")

        print("-" * 50)

    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {config.MODEL_SAVE_DIR}/")

    visualizer.save_final_plot(best_val_loss)
    visualizer.close()


if __name__ == "__main__":
    main()
