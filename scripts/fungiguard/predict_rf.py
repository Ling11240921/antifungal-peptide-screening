import argparse
import csv
import sys
import numpy as np
import pandas as pd
import joblib

from load_and_plot import read_fasta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fasta")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_len", type=int, default=100)
    args = parser.parse_args()

    ids, sequences = read_fasta(args.fasta, max_len=args.max_len)
    print(f"Loaded {len(sequences)} sequences", flush=True)

    model = joblib.load(args.model)

    X = np.array(sequences)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Prediction", "Probability"])
        for ident, prediction, probability in zip(
            ids, predictions, probabilities
        ):
            writer.writerow([
                ident,
                int(prediction),
                float(probability),
            ])

    print(f"Saved {len(sequences)} predictions", flush=True)


if __name__ == "__main__":
    main()
