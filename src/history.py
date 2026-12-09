"""Read and plot epoch histories without fitting a model."""
from pathlib import Path
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def learning_curve_figure(history, title):
    """Keras CSVLogger uses zero-based epochs; display one-based numbering."""
    epochs = history["epoch"] + 1
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, metric in zip(fig.subplots(1, 2), ("loss", "accuracy")):
        ax.plot(epochs, history[metric], label="Training")
        validation_column = f"val_{metric}"
        if validation_column in history and history[validation_column].notna().any():
            ax.plot(epochs, history[validation_column], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=metric.capitalize())
        if metric == "accuracy":
            ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle(title)
    return fig


def save_learning_curves(history_path, output_path, title):
    history = pd.read_csv(history_path)
    fig = learning_curve_figure(history, title)
    fig.savefig(Path(output_path), dpi=150)
    fig.clear()
