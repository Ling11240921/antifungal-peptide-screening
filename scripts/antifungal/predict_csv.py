import argparse
import math
import pandas as pd
from antifungal.predict import predict_MIC

def main():
    parser = argparse.ArgumentParser(description="Batch predict antifungal peptides from CSV")
    parser.add_argument("-i", "--input", required=True, help="input CSV file")
    parser.add_argument("-o", "--output", required=True, help="output CSV file")
    parser.add_argument("-c", "--column", default="sequence", help="sequence column name")
    parser.add_argument("-b", "--batch-size", type=int, default=10, help="batch size")
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    if args.column not in df.columns:
        raise SystemExit(
            f"Column not found: {args.column}. Available columns: {list(df.columns)}"
        )

    seqs = (
        df[args.column]
        .astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
        .str.upper()
        .tolist()
    )

    total = len(seqs)
    batches = math.ceil(total / args.batch_size)

    all_pred = {}

    for batch_idx in range(batches):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, total)

        print(f"Running {start + 1}-{end} / {total}", flush=True)

        batch_seqs = seqs[start:end]
        pred = predict_MIC(batch_seqs)

        for key, values in pred.items():
            all_pred.setdefault(key, []).extend(values)

    for key, values in all_pred.items():
        df[key] = values

    df.to_csv(args.output, index=False)

    print(f"Done: {total} sequences -> {args.output}", flush=True)

if __name__ == "__main__":
    main()
