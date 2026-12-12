from itertools import combinations
from pathlib import Path

import pandas as pd

from turkish_feedback.dataset_audit import (
    AUDIT_COLUMNS,
    build_audit_keys,
    calculate_overlap,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SPLITS = ("train", "validation", "test")


def main() -> None:
    keys_by_split = {}
    for split in SPLITS:
        path = DATA_DIR / split / f"{split}-00000-of-00001.parquet"
        frame = pd.read_parquet(path, columns=AUDIT_COLUMNS, engine="pyarrow")
        keys_by_split[split] = build_audit_keys(frame)

    print("pair\tkey\tunique_overlap\tleft_affected_rows\tright_affected_rows")
    for left, right in combinations(SPLITS, 2):
        for key, left_values in keys_by_split[left].items():
            counts = calculate_overlap(left_values, keys_by_split[right][key])
            print(
                f"{left}-{right}\t{key}\t{counts['unique_overlap']}\t"
                f"{counts['left_affected_rows']}\t{counts['right_affected_rows']}"
            )


if __name__ == "__main__":
    main()
