from pathlib import Path

TRAINING_DIR = Path("training_data/train")
FETCH_OUTPUT = TRAINING_DIR / "training.parquet"
TRAINED_MODEL = Path("track_pileup_xgb.json")
