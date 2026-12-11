import json
import logging
from pathlib import Path
from typing import Optional

import typer

DEFAULT_DATASET = "mc23_13p6TeV:mc23_13p6TeV.601589.PhPy8EG_A14_ttbar_hdamp258p75_nonallhadron.deriv.DAOD_FTAG1.e8549_s4369_r16083_p7085"

app = typer.Typer(help="Fetch, train, and test the CalRatio track pileup classifier.")


@app.command()
def fetch(
    dataset: str = typer.Argument(DEFAULT_DATASET, help="Rucio dataset identifier."),
    output: Path = typer.Option(Path("training.parquet"), "--output", "-o"),
    num_files: Optional[int] = typer.Option(None, "--num-files", "-f", min=1),
    count: Optional[int] = typer.Option(None, "--count", "-n", min=1),
    ignore_cache: bool = False,
):
    """Fetch labeled tracks from a Rucio MC dataset into numbered Parquet files."""
    from .fetch.query import RunConfig, run_fetch

    logging.basicConfig(level=logging.INFO)
    run_fetch(dataset, RunConfig(ignore_cache, str(output), count, num_files))


@app.command()
def train(
    data: Path = typer.Argument(..., exists=True),
    output: Path = typer.Option(Path("track_pileup_xgb.json"), "--output", "-o"),
    plot_dir: Optional[Path] = None,
):
    """Train on a Parquet file or a directory of shards and save the best model."""
    from .train.training import train as train_model

    train_model(data, output, plot_dir)


@app.command()
def test(
    data: Path = typer.Argument(..., exists=True),
    model: Path = typer.Option(..., exists=True, dir_okay=False),
    threshold: float = typer.Option(0.5, min=0, max=1),
):
    """Report ROC AUC and class counts on independent labeled tracks."""
    from .evaluation import evaluate

    typer.echo(json.dumps(evaluate(data, model, threshold), indent=2))


if __name__ == "__main__":
    app()
