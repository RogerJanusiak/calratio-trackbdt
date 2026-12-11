import json
import logging
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import typer
from rich import get_console

from .paths import FETCH_OUTPUT, TRAINED_MODEL, TRAINING_DIR

DEFAULT_DATASET = "mc23_13p6TeV:mc23_13p6TeV.601589.PhPy8EG_A14_ttbar_hdamp258p75_nonallhadron.deriv.DAOD_FTAG1.e8549_e8528_s4369_s4370_r16083_r15970_p7349"

app = typer.Typer(no_args_is_help=True, help="Fetch, train, and test the CalRatio track pileup classifier.")


@app.command()
def fetch(
    dataset: str = typer.Argument(DEFAULT_DATASET, help="Rucio dataset identifier."),
    output: Path = typer.Option(FETCH_OUTPUT, "--output", "-o"),
    num_files: Optional[int] = typer.Option(None, "--num-files", "-f", min=1, help="Input file limit (default: 1)."),
    all_files: bool = typer.Option(False, "--all-files", help="Request the full dataset."),
    count: Optional[int] = typer.Option(None, "--count", "-n", min=1),
    ignore_cache: bool = False,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show ServiceX diagnostics."),
):
    """Fetch labeled tracks from a Rucio MC dataset into numbered Parquet files."""
    from servicex.query_core import ServiceXException
    from servicex.servicex_adapter import AuthorizationError

    from .fetch.query import RunConfig, run_fetch

    if all_files and num_files is not None:
        raise typer.BadParameter("Choose either --all-files or --num-files.")
    if not all_files and num_files is None:
        num_files = 1

    logging.basicConfig(format="%(message)s")
    logging.getLogger("calratiotrackbdt.fetch").setLevel(logging.INFO)
    service_log = logging.getLogger("servicex.query_core")
    service_log.propagate = False  # ServiceX installs its own console handler.
    service_log.setLevel(logging.INFO if verbose else logging.ERROR)
    limit = "all files" if all_files else f"file limit {num_files}"
    typer.echo(f"Fetching {dataset} ({limit}) …", err=True)
    try:
        # ServiceX prints raw HTTP error bodies directly to Rich before raising.
        with nullcontext() if verbose else get_console().capture():
            run_fetch(dataset, RunConfig(ignore_cache, str(output), count, num_files))
    except (ServiceXException, AuthorizationError, ValueError, RuntimeError, OSError) as exc:
        if verbose:
            raise
        message = str(exc)
        submission_error = re.match(r"ServiceX WebAPI Error during transformation submission: (\d+) -", message)
        if submission_error:
            message = f"ServiceX rejected the fetch request (HTTP {submission_error[1]}). Run with --verbose for details."
        typer.echo(f"Error: {message}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def train(
    data: Path = typer.Argument(TRAINING_DIR, exists=True),
    output: Path = typer.Option(TRAINED_MODEL, "--output", "-o"),
    plot_dir: Optional[Path] = None,
):
    """Train on a Parquet file or a directory of shards and save the best model."""
    from .train.training import train as train_model

    train_model(data, output, plot_dir)


@app.command()
def test(
    data: Path = typer.Argument(TRAINING_DIR, exists=True),
    model: Path = typer.Option(TRAINED_MODEL, exists=True, dir_okay=False),
    threshold: float = typer.Option(0.5, min=0, max=1),
):
    """Report ROC AUC and class counts on the selected labeled tracks."""
    from .evaluation import evaluate

    typer.echo(json.dumps(evaluate(data, model, threshold), indent=2))


if __name__ == "__main__":
    app()
