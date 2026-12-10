from pathlib import Path
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time

folder = Path(os.environ["MAPLE_DIR"])
root = Path((folder / "source_root.txt").read_text().strip())
manifest = json.loads(
    (folder / "weights_manifest.json").read_text(encoding="utf-8")
)
weights = {
    name: Path(manifest[name]["path"])
    for name in ["antifungal.pt", "knowledge_transformer.pt"]
}

with (folder / "input.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    sequences = [r["sequence"] for r in csv.DictReader(f)]

assert len(sequences) == len(set(sequences)) == 3971
assert all(
    s and set(s) <= set("ACDEFGHIKLMNPQRSTVWY")
    for s in sequences
)

for name, path in weights.items():
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != manifest[name]["sha256"]:
        raise RuntimeError("权重校验失败：" + name)

def check_result(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(expected), "结果条数不一致"
    assert [r["sequence"] for r in rows] == expected, "序列顺序不一致"
    for row in rows:
        p = float(row["prob_antifungal"])
        assert math.isfinite(p) and 0 <= p <= 1, "概率异常"
    return rows

all_rows = []
size = 50
total_batches = math.ceil(len(sequences) / size)

for index, start in enumerate(range(0, len(sequences), size), 1):
    batch = sequences[start:start + size]
    prefix = folder / "batches" / f"batch_{index:04d}"
    inp = Path(str(prefix) + "_input.csv")
    out = Path(str(prefix) + "_output.csv")
    log = Path(str(prefix) + ".log")

    # 仅跳过已经完整通过校验的批次。
    existing = None
    if out.is_file():
        try:
            existing = check_result(out, batch)
        except Exception:
            backup = Path(str(out) + f".invalid_{time.time_ns()}")
            out.rename(backup)

    if existing is not None:
        all_rows.extend(existing)
        print(f"跳过已完成批次：{index}/{total_batches}", flush=True)
        continue

    with inp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence"])
        writer.writerows((s,) for s in batch)

    args = [
        sys.executable, "-u", str(root / "predict.py"),
        "--input_csv", str(inp),
        "--output_csv", str(out),
        "--checkpoint", str(weights["antifungal.pt"]),
        "--knowledge_transformer_ckpt",
        str(weights["knowledge_transformer.pt"]),
        "--label_cols", "antifungal",
        "--esm_model", "esm2_t12_35M_UR50D",
        "--max_seq_len", "700",
        "--batch_size", "1",
        "--device", "cpu",
    ]

    with (folder / "commands_prediction.jsonl").open("a") as f:
        f.write(json.dumps(args) + "\n")

    print(
        f"开始批次 {index}/{total_batches}："
        f"{start + 1}–{start + len(batch)}/3971",
        flush=True,
    )

    with log.open("w") as f:
        result = subprocess.run(
            args,
            cwd=root,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=3600,
            check=False,
        )

    if result.returncode:
        raise RuntimeError(
            f"第{index}批退出码{result.returncode}，详见{log}"
        )

    all_rows.extend(check_result(out, batch))
    print(f"完成：{len(all_rows)}/3971", flush=True)

assert len(all_rows) == 3971
assert [r["sequence"] for r in all_rows] == sequences

destination = folder / "MAPLE_predictions_full.csv"
with destination.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "source_row", "sequence", "prob_antifungal", "positive"
    ])
    for index, row in enumerate(all_rows, 1):
        probability = float(row["prob_antifungal"])
        writer.writerow([
            index, row["sequence"], probability, probability >= 0.5
        ])

summary = {
    "model": "MAPLE",
    "record_type": "本次复核运行",
    "rows": len(all_rows),
    "missing": 0,
    "positive": sum(
        float(r["prob_antifungal"]) >= 0.5 for r in all_rows
    ),
    "positive_rule": "prob_antifungal >= 0.5",
    "outer_batch_size": 50,
    "model_batch_size": 1,
    "device": "cpu",
    "esm_model": "esm2_t12_35M_UR50D",
    "max_seq_len": 700,
    "validation": "passed",
}
(folder / "validation.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
