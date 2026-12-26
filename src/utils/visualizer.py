"""
Training Visualization
Real-time plotting of training and validation losses
"""

import os

import matplotlib.pyplot as plt
import matplotlib.style as style
import numpy as np


class LossVisualizer:
    """Plots the training and validation loss after every epoch.

    Args:
        save_dir (str): directory to save the plots in.
    """

    def __init__(self, save_dir: str = "plots"):
        self.save_dir = save_dir
        self.train_losses = []
        self.val_losses = []
        self.epochs = []

        os.makedirs(save_dir, exist_ok=True)

        style.use("seaborn-v0_8" if "seaborn-v0_8" in style.available else "default")
        plt.rcParams["figure.figsize"] = (12, 8)
        plt.rcParams["font.size"] = 12

        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 10))
        self.fig.suptitle("Seq2Seq Training Progress", fontsize=16, fontweight="bold")

        # turning on interactive mode, so the window updates during training
        plt.ion()

        print(f"Loss visualization initialized. Plots will be saved to: {save_dir}/")

    def update(self, epoch: int, train_loss: float, val_loss: float):
        """Add the losses of one epoch and redraw the plots.

        Args:
            epoch (int): epoch index, starting at 0.
            train_loss (float): training loss for this epoch.
            val_loss (float): validation loss for this epoch.
        """
        self.epochs.append(epoch + 1)  # 1-indexed for display
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)

        self.ax1.clear()
        self.ax2.clear()

        self.ax1.plot(
            self.epochs,
            self.train_losses,
            "b-",
            linewidth=2,
            label="Training Loss",
            marker="o",
        )
        self.ax1.plot(
            self.epochs,
            self.val_losses,
            "r-",
            linewidth=2,
            label="Validation Loss",
            marker="s",
        )
        self.ax1.set_xlabel("Epoch")
        self.ax1.set_ylabel("Loss")
        self.ax1.set_title("Training & Validation Loss")
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)

        self.ax1.text(
            0.02,
            0.98,
            f"Latest - Train: {train_loss:.4f}, Val: {val_loss:.4f}",
            transform=self.ax1.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

        if len(self.train_losses) > 1:
            train_improvement = [
                (self.train_losses[0] - loss) for loss in self.train_losses
            ]
            val_improvement = [(self.val_losses[0] - loss) for loss in self.val_losses]

            self.ax2.plot(
                self.epochs,
                train_improvement,
                "b-",
                linewidth=2,
                label="Training Improvement",
                marker="o",
            )
            self.ax2.plot(
                self.epochs,
                val_improvement,
                "r-",
                linewidth=2,
                label="Validation Improvement",
                marker="s",
            )
            self.ax2.axhline(y=0, color="k", linestyle="--", alpha=0.5)
            self.ax2.set_xlabel("Epoch")
            self.ax2.set_ylabel("Loss Improvement (from start)")
            self.ax2.set_title("Training Progress (Improvement from Start)")
            self.ax2.legend()
            self.ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.draw()
        # pausing briefly, since the window only redraws while matplotlib is idle
        plt.pause(0.01)

        plot_path = os.path.join(self.save_dir, "training_progress.png")
        self.fig.savefig(plot_path, dpi=300, bbox_inches="tight")

        print(
            f"📊 Epoch {epoch + 1}: Train Loss = {train_loss:.4f}, "
            f"Val Loss = {val_loss:.4f}"
        )

    def save_final_plot(self, best_val_loss: float):
        """Save the final plot with the best epoch marked and print a summary.

        Args:
            best_val_loss (float): lowest validation loss of the run.
        """
        if self.val_losses:
            best_epoch = np.argmin(self.val_losses) + 1
            self.ax1.axvline(
                x=best_epoch,
                color="green",
                linestyle="--",
                alpha=0.7,
                label=f"Best Val Loss: {best_val_loss:.4f} (Epoch {best_epoch})",
            )
            self.ax1.legend()

        final_path = os.path.join(self.save_dir, "final_training_results.png")
        self.fig.savefig(final_path, dpi=300, bbox_inches="tight")

        print(f"Final training plot saved to: {final_path}")

        if len(self.train_losses) > 0:
            print("\nTraining Summary:")
            print(f"   Initial Train Loss: {self.train_losses[0]:.4f}")
            print(f"   Final Train Loss: {self.train_losses[-1]:.4f}")
            train_improvement = self.train_losses[0] - self.train_losses[-1]
            print(f"   Train Improvement: {train_improvement:.4f}")
            print(f"   Initial Val Loss: {self.val_losses[0]:.4f}")
            print(f"   Best Val Loss: {best_val_loss:.4f}")
            print(f"   Val Improvement: {self.val_losses[0] - best_val_loss:.4f}")

    def close(self):
        """Close the plot window."""
        plt.ioff()
        plt.close(self.fig)


# Quick test function
def test_visualizer():
    """Test the visualizer with fake data"""
    visualizer = LossVisualizer("test_plots")

    # Simulate training with decreasing loss
    np.random.seed(42)
    for epoch in range(10):
        # Simulate realistic loss curves
        train_loss = 5.0 * np.exp(-epoch * 0.3) + np.random.normal(0, 0.1)
        val_loss = 5.2 * np.exp(-epoch * 0.25) + np.random.normal(0, 0.15)

        visualizer.update(epoch, train_loss, val_loss)

        # Simulate training time
        import time

        time.sleep(0.5)

    visualizer.save_final_plot(min(visualizer.val_losses))
    visualizer.close()

    print("Visualizer test completed!")


if __name__ == "__main__":
    test_visualizer()
