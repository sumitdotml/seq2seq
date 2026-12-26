import matplotlib

matplotlib.use("Agg")

from src.utils import LossVisualizer


def test_both_plots_are_saved(tmp_path):
    visualizer = LossVisualizer(str(tmp_path))

    for epoch, (train_loss, val_loss) in enumerate([(4.0, 4.2), (3.5, 4.0)]):
        visualizer.update(epoch, train_loss, val_loss)
    visualizer.save_final_plot(best_val_loss=4.0)
    visualizer.close()

    saved = sorted(path.name for path in tmp_path.iterdir())
    assert saved == ["final_training_results.png", "training_progress.png"]
