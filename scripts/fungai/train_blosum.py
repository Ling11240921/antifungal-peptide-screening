from pathlib import Path
import csv
import json
import os
import random
import runpy
import sys

import numpy as np
import tensorflow as tf

folder = Path(os.environ["NEW"])
root = Path((folder / "source_root.txt").read_text())
entry = root / "src/antifungal_classifier/antifungal_1dcnn_bilstm_classifier.py"

random.seed(4)
np.random.seed(4)
tf.random.set_seed(4)

with (folder / "input.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    sequences = [r["sequence"] for r in csv.DictReader(f)]

assert len(sequences) == len(set(sequences)) == 3971

with (folder / "inference.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Sequence"])
    writer.writerows((s,) for s in sequences)

sys.path.insert(0, str(entry.parent))
os.chdir(root)

sys.argv = [
    str(entry),
    "--training_data", str(root / "datasets/data_combined_train.csv"),
    "--testing_data", "",
    "--inference_data", str(folder / "inference.csv"),
    "--epochs", "20",
    "--batch_size", "16",
    "--max_len", "35",
    "--min_len", "10",
    "--embed_type", "blosum",
    "--blosum_path", str(root / "datasets/BLOSUM.csv"),
    "--save_model", str(folder / "blosum_retrained.h5"),
    "--save_output", str(folder / "predictions.csv"),
]

(folder / "training_configuration.json").write_text(
    json.dumps({
        "record_type": "新训练的复核模型，不是历史权重",
        "seed": 4,
        "epochs": 20,
        "batch_size": 16,
        "min_len": 10,
        "max_len": 35,
        "checkpoint": "final epoch",
        "validation_used": False,
        "argv": sys.argv,
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

runpy.run_path(str(entry), run_name="__main__")
