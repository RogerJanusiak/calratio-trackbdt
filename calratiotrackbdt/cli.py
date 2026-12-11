import json
import logging
from pathlib import Path
from typing import Optional

import typer

DEFAULT_DATASET = "mc23_13p6TeV:mc23_13p6TeV.601589.PhPy8EG_A14_ttbar_hdamp258p75_nonallhadron.deriv.DAOD_FTAG1.e8549_e8528_s4369_s4370_r16083_r15970_p7349"

app = typer.Typer(no_args_is_help=True, help="Fetch, train, and test the CalRatio track pileup classifier.")


@app.command()
def fetch(
    dataset: str = typer.Argument(DEFAULT_DATASET, help="Rucio dataset identifier."),
    output: Path = typer.Option(Path("training.parquet"), "--output", "-o"),
    num_files: Optional[int] = typer.Option(None, "--num-files", "-f", min=1),
    count: Optional[int] = typer.Option(None, "--count", "-n", min=1),
    ignore_cache: bool = False,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show ServiceX diagnostics."),
):
    """Fetch labeled tracks from a Rucio MC dataset into numbered Parquet files."""
    from servicex.query_core import ServiceXException
    from servicex.servicex_adapter import AuthorizationError

    from .fetch.query import RunConfig, run_fetch

    logging.basicConfig(format="%(message)s")
    logging.getLogger("calratiotrackbdt.fetch").setLevel(logging.INFO)
    service_log = logging.getLogger("servicex.query_core")
    service_log.propagate = False  # ServiceX installs its own console handler.
    service_log.setLevel(logging.INFO if verbose else logging.ERROR)
    typer.echo(f"Fetching {dataset} …", err=True)
    try:
        run_fetch(dataset, RunConfig(ignore_cache, str(output), count, num_files))
    except (ServiceXException, AuthorizationError, ValueError, RuntimeError, OSError) as exc:
        if verbose:
            raise
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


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
