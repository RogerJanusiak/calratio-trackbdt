import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Training parameters, fixed to match the original cut_training notebook.
FEATURES = ["pt", "phi", "eta", "d0", "qOverP", "delta_z0", "theta"]
LABEL = "pileup"
SAMPLE_SIZE = 2_000_000
TEST_SIZE = 0.2
RANDOM_STATE = 42
METRIC = "auc"
NUM_BOOST_ROUND = 500
EARLY_STOPPING_ROUNDS = 20

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": METRIC,
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": RANDOM_STATE,
    "tree_method": "hist",
}


def load_data(input_path: Path) -> pd.DataFrame:
    columns = FEATURES + [LABEL]
    logger.info("Reading %s (columns=%s)", input_path, columns)
    df = pd.read_parquet(input_path, columns=columns)

    if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(df):
        df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

    logger.info("Class counts:\n%s", df[LABEL].value_counts())

    return df


def train(
    input_path: Path, output_model: Path, plot_dir: Optional[Path] = None
) -> xgb.Booster:
    df = load_data(input_path)

    X = df[FEATURES]
    y = df[LABEL]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    counts = y_train.value_counts()
    scale_pos_weight = counts.loc[0] / counts.loc[1]
    logger.info("scale_pos_weight=%.3f (n_neg=%d, n_pos=%d)", scale_pos_weight, counts.loc[0], counts.loc[1])
    params = {**PARAMS, "scale_pos_weight": scale_pos_weight}

    evals_result: dict = {}

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=evals_result,
        verbose_eval=10,
        callbacks=[
            xgb.callback.EarlyStopping(
                rounds=EARLY_STOPPING_ROUNDS,
                metric_name=METRIC,
                data_name="val",
                maximize=(METRIC == "auc"),
                save_best=True,
            )
        ],
    )

    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output_model))
    logger.info("Model saved to %s", output_model)

    if plot_dir is not None:
        save_plots(model, evals_result, dtrain, dval, plot_dir)

    return model


def save_plots(
    model: xgb.Booster,
    evals_result: dict,
    dtrain: xgb.DMatrix,
    dval: xgb.DMatrix,
    plot_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)

    train_metric = evals_result["train"][METRIC]
    val_metric = evals_result["val"][METRIC]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(train_metric, label="train")
    ax.plot(val_metric, label="val")
    ax.set_xlabel("boosting round")
    ax.set_ylabel(METRIC)
    ax.legend()
    fig.savefig(plot_dir / f"{METRIC}_curve.png")
    plt.close(fig)

    train_scores = model.predict(dtrain)
    val_scores = model.predict(dval)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(
        train_scores,
        bins=100,
        range=(0, 1),
        histtype="step",
        linewidth=1.5,
        density=True,
        label="train",
    )
    ax.hist(
        val_scores,
        bins=100,
        range=(0, 1),
        histtype="step",
        linewidth=1.5,
        density=True,
        label="val",
    )
    ax.set_xlabel("model score")
    ax.set_ylabel("density")
    ax.legend()
    fig.savefig(plot_dir / "score_distribution.png")
    plt.close(fig)

    logger.info("Plots saved to %s", plot_dir)
