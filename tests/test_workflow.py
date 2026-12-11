import json
from pathlib import Path
from unittest.mock import Mock

import awkward as ak
import numpy as np
import pandas as pd
import uproot
from typer.testing import CliRunner

from calratiotrackbdt.cli import DEFAULT_DATASET, app
from calratiotrackbdt.fetch import query
from calratiotrackbdt.train.training import FEATURES


def test_fetch_dataset_selection(monkeypatch):
    fetch = Mock()
    monkeypatch.setattr(query, "run_fetch", fetch)
    for args, expected in [([], DEFAULT_DATASET), (["scope:other"], "scope:other")]:
        result = CliRunner().invoke(app, ["fetch", *args])
        assert result.exit_code == 0, result.exception
        assert fetch.call_args.args[0] == expected


def test_fetch_train_evaluate(tmp_path, monkeypatch):
    runner = CliRunner()
    root = tmp_path / "events.root"
    origins = np.tile([0, 2, 2048, -500], 75)
    z0 = np.where(origins == 2, 10.0, 0.0)
    fields = {name: np.ones(len(z0)) for name in
              ["pt", "eta", "phi", "d0", "qOverP", "theta", "track_vz", "mcEventWeight"]}
    fields.update(origin=origins, pv_z=np.full(len(z0), 3.0), z0=z0)
    with uproot.recreate(root) as f:
        f.mktree("atlas_xaod_tree", {k: ak.unflatten(v, 4) for k, v in fields.items()})

    def deliver(spec, **kwargs):
        assert spec.Sample[0].Name == query.sample_name
        assert kwargs["ignore_local_cache"]
        return {query.sample_name: [str(root)]}

    monkeypatch.setattr(query, "deliver", deliver)
    monkeypatch.chdir(tmp_path)
    shard = tmp_path / "training_data/train/training_000.parquet"
    result = runner.invoke(app, ["fetch", "scope:dataset",
                                 "-n", "160", "--ignore-cache"])
    assert result.exit_code == 0, result.exception
    tracks = pd.read_parquet(shard)
    assert len(tracks) == 160
    assert set(tracks.origin) == {0, 2, 2048}
    assert (tracks.pileup == (tracks.origin == 2)).all()
    assert (tracks.delta_z0 == tracks.z0 - 2).all()
    assert runner.invoke(app, ["train"]).exit_code == 0
    scored = runner.invoke(app, ["test"])
    assert scored.exit_code == 0, scored.exception
    assert json.loads(scored.stdout)["tracks"] == len(tracks)
    model = tmp_path / "trained.json"
    train = tmp_path / "train.parquet"
    test = tmp_path / "test.parquet"
    tracks.iloc[:120].to_parquet(train)
    tracks.iloc[120:].to_parquet(test)
    result = runner.invoke(app, ["train", str(train), "-o", str(model)])
    assert result.exit_code == 0, result.exception
    for path in [model, Path(__file__).resolve().parents[1] / "models/track_pileup_xgb.json"]:
        result = runner.invoke(app, ["test", str(test), "--model", str(path)])
        assert result.exit_code == 0, result.exception
        report = json.loads(result.stdout)
        assert report["tracks"] == 40
        assert 0 <= report["roc_auc"] <= 1
        assert json.loads(path.read_text())["learner"]["feature_names"] == FEATURES


def test_empty_dataset_reports_lookup_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(query, "download_raw_data", lambda *args: {query.sample_name: []})
    result = CliRunner().invoke(app, ["fetch", "scope:empty", "-o", str(tmp_path / "data.parquet")])
    assert result.exit_code == 1
    assert "zero files" in result.output
    assert "scope:empty" in result.output
    assert "Traceback" not in result.output
    assert not list(tmp_path.glob("*.parquet"))


def test_fetch_file_limits(monkeypatch):
    fetch = Mock()
    monkeypatch.setattr(query, "run_fetch", fetch)
    for args, limit in [([], 1), (["-f", "4"], 4), (["--all-files"], None)]:
        assert CliRunner().invoke(app, ["fetch", *args]).exit_code == 0
        assert fetch.call_args.args[1].num_files == limit
    assert CliRunner().invoke(app, ["fetch", "-f", "2", "--all-files"]).exit_code == 2


def test_submission_error_hides_server_html(monkeypatch):
    from rich import get_console

    def reject(*args, **kwargs):
        get_console().log("<html>Internal Server Error</html>")
        raise RuntimeError("ServiceX WebAPI Error during transformation submission: 500 - <html>error</html>")

    monkeypatch.setattr(query, "deliver", reject)
    result = CliRunner().invoke(app, ["fetch"])
    assert result.exit_code == 1
    assert "HTTP 500" in result.output
    assert "<html>" not in result.output


def test_evaluation_defaults_to_local_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = Path("training_data/train")
    model = Path("track_pileup_xgb.json")
    data.mkdir(parents=True)
    model.touch()
    evaluate = Mock(return_value={"tracks": 10})
    monkeypatch.setattr("calratiotrackbdt.evaluation.evaluate", evaluate)
    result = CliRunner().invoke(app, ["test"])
    assert result.exit_code == 0, result.exception
    evaluate.assert_called_once_with(data, model, 0.5)
