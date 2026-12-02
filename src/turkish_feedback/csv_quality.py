"""Validate the structure of feedback CSV files."""

import csv
from pathlib import Path
from statistics import median


def validate_csv(path: str | Path) -> None:
    """Raise an exception if the file does not meet the feedback CSV schema."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, delimiter=",", strict=True)
            record_number = 1
            first_line = 1
            try:
                header = next(reader, None)
                if not header:
                    raise ValueError(f"{path}: CSV dosyası boş veya başlık satırı boş.")
                if len(header) != len(set(header)):
                    raise ValueError(f"{path}: CSV başlığında yinelenen sütun adları var.")
                if "feedback_text" not in header:
                    raise ValueError(f"{path}: Zorunlu feedback_text sütunu eksik.")

                while True:
                    record_number += 1
                    first_line = reader.line_num + 1
                    row = next(reader, None)
                    if row is None:
                        break
                    if len(row) != len(header):
                        raise ValueError(
                            f"{path}: CSV kaydı {record_number} "
                            f"(fiziksel satır aralığı {first_line}-{reader.line_num}) "
                            f"için {len(header)} alan bekleniyordu, {len(row)} bulundu."
                        )
            except csv.Error as error:
                raise ValueError(
                    f"{path}: CSV kaydı {record_number} "
                    f"(fiziksel satır aralığı {first_line}-{reader.line_num}) "
                    f"okunamadı. CSV biçimi geçersiz. ({error})"
                ) from error
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{path}: CSV dosyası bulunamadı.") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: CSV dosyası geçerli UTF-8 içermiyor.") from error

def analyze_csv_quality(path: str | Path) -> dict:
    validate_csv(path)

    total_records = 0 
    empty_feedback_count = 0 
    duplicate_count = 0
    seen_feedback = set()
    lengths = []


    with Path(path).open(encoding= "utf-8-sig", newline= "") as source:
        reader = csv.DictReader(source, delimiter = ",", strict = True)
        
        for row in reader:
            total_records += 1
            feedback = row["feedback_text"].strip()
            if feedback == "":
                empty_feedback_count += 1

            else:
                if feedback in seen_feedback:
                    duplicate_count += 1

                else:
                    seen_feedback.add(feedback)   

                lengths.append(len(feedback))   


    if not lengths == []:
        min_length = min(lengths)
        max_length = max(lengths)
        median_length = median(lengths)

    else:
        min_length = None
        max_length = None 
        median_length = None
    
                  

    return {
        "total_records": total_records,
        "empty_feedback_count": empty_feedback_count,
        "duplicate_count": duplicate_count,
        "min_length": min_length,
        "max_length": max_length,
        "median_length": median_length,


    }