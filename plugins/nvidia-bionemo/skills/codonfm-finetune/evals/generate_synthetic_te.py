#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate authored inputs for preprocessing checks, without external data."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


def generate(output_dir: Path) -> None:
    codons = ("GCT", "GAA", "TTC", "GGT", "AAG", "CCT", "TAC", "CTG", "AAC", "GAC", "TCT", "CGT")
    folds = (*range(8), 8, 8, 9, 9)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(("transcript_id", "tx_sequence", "utr5_size", "cds_size", "mean_te", "fold"))
    for index, fold in enumerate(folds):
        utr5 = "ACGT" * (1 + index % 3)
        cds = "ATG" + "".join(codons[(index + offset) % len(codons)] for offset in range(6 + index)) + "TAA"
        writer.writerow((f"SYNTHETIC_TE_{index + 1:03d}", utr5 + cds + "TGCATGCA", len(utr5), len(cds), f"{0.5 + index / 8:.3f}", fold))
    data = buffer.getvalue().encode("utf-8")
    provenance = {
        "kind": "NVIDIA-authored synthetic preprocessing fixture",
        "license": "Apache-2.0",
        "generator": "../generate_synthetic_te.py",
        "method": "Fixed authored codon cycle, synthetic identifiers, arithmetic labels (0.5 + row_index/8), and predetermined fold groups. No external source data is read or copied.",
        "purpose": "Exercise transcript-to-CDS extraction, label preservation, and fold-preserving 8/2/2 splits.",
        "biological_measurements": False,
        "limitations": "Does not establish biological accuracy, scientific performance, or a trained model.",
        "rows": 12,
        "split_counts": {"train": 8, "val": 2, "test": 2},
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "synthetic_te_smoke.tsv").write_bytes(data)
    (output_dir / "synthetic_te_smoke.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "files")
    generate(parser.parse_args().output_dir)
