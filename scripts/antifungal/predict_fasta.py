import argparse
import csv
from antifungal.predict import predict_MIC

def read_fasta(path):
    records = []
    name = None
    seq_parts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name and seq_parts:
                    records.append((name, "".join(seq_parts)))
                name = line[1:].strip() or f"seq_{len(records)+1}"
                seq_parts = []
            else:
                seq_parts.append(line.strip())
    if name and seq_parts:
        records.append((name, "".join(seq_parts)))
    return records

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="input FASTA")
    parser.add_argument("-o", "--output", required=True, help="output CSV")
    args = parser.parse_args()

    records = read_fasta(args.input)
    names = [r[0] for r in records]
    seqs = [r[1] for r in records]

    pred = predict_MIC(seqs)
    fields = ["id"] + list(pred.keys())

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, name in enumerate(names):
            row = {"id": name}
            for key, values in pred.items():
                row[key] = values[i]
            writer.writerow(row)

    print(f"Done: {len(records)} sequences -> {args.output}")

if __name__ == "__main__":
    main()
