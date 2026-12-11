# calratiotrackbdt

Train and evaluate the XGBoost classifier used by the CalRatio trigger emulation to distinguish pileup tracks from other tracks. Higher scores indicate pileup. The original model is available in [models/track_pileup_xgb.json](models/track_pileup_xgb.json).

## Install

Use Python 3.10 or newer. Fetching requires a configured ServiceX instance with access to the Rucio dataset. Training and evaluation run locally on labeled Parquet files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Fetch, train, and test

By default, `trackbdt fetch` uses the `p7349` FTAG1 production of the original ttbar MC sample, `mc23_13p6TeV:mc23_13p6TeV.601589.PhPy8EG_A14_ttbar_hdamp258p75_nonallhadron.deriv.DAOD_FTAG1.e8549_e8528_s4369_s4370_r16083_r15970_p7349`. The original model used the `p7085` container, which now lists zero files in Rucio. Pass a different Rucio dataset identifier as the first argument to override it. A bare fetch requests one input file and writes all its labeled tracks. Use `-f N` to request more files or `--all-files` for the entire dataset. Fetch writes numbered shards such as `training_data/train/training_000.parquet`. Train reads that directory and saves `track_pileup_xgb.json` in the working directory. Test reads the same directory and loads that model.

```bash
trackbdt fetch
trackbdt train
trackbdt test
```

Use a fresh shard directory when switching datasets. To choose a different location, pass a shard filename prefix with `fetch -o` and the corresponding directory to `train` or `test`.

Add `--verbose` to `trackbdt fetch` to see ServiceX diagnostics, including the transform ID.

The query reads InDetTrackParticles from events with a primary vertex. It obtains the track origin from the truth tool or the FTAG decoration, drops unresolved origins, and labels a track as pileup when origin bit 1 (mask 2) is set. The feature order is `pt` (GeV), `phi`, `eta`, `d0`, `qOverP`, `delta_z0`, and `theta`. The longitudinal displacement is `z0 + track_vz - pv_z` in mm.

The trainer samples up to two million tracks and uses the original seeded 80/20 track split for training and early stopping. With the default paths, the reported metrics include training tracks. For an independent test, fetch a disjoint MC sample and pass its Parquet file or directory to the saved model. The test command reports ROC AUC and a confusion matrix at the selected pileup threshold.

```bash
trackbdt fetch "$TEST_RUCIO_DID" -o training_data/test/tracks.parquet
trackbdt test training_data/test
```

## Use with calratioemulation

Point the emulation at the original model from this checkout, or set the same variable to the absolute path of a newly trained JSON model.

```bash
export CALRATIO_TRACK_MODEL="$PWD/models/track_pileup_xgb.json"
```

The fetch query, training configuration, and bundled model were recovered from calratioemulation revision `b22bc3d`. The local regression test exercises the CLI with synthetic ROOT data and both model files. Run it with `python -m pytest`.
