"""Doi chieu du doan tren tap dev voi dap an va cach giu nguyen cau."""

import argparse
import hashlib
import json
from pathlib import Path
from unicodedata import normalize

import torch

from predict import Proofreader
from validate_data import read_data


def canonical(text):
    # Giu nguyen chu hoa, dau cau va dau tieng Viet khi cham.
    return " ".join(normalize("NFC", text).split())


def summarize(rows, method):
    exact = clean = changed_clean = 0
    for row in rows:
        source = canonical(row["source"])
        target = canonical(row["target"])
        output = canonical(row[method])
        exact += output == target
        if source == target:
            clean += 1
            changed_clean += output != source
    return dict(total=len(rows), exact=exact, clean=clean, changed_clean=changed_clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="Đường dẫn JSON mới để lưu kết quả")
    args = parser.parse_args()
    rows = [r for r in read_data(args.data) if r["split"] == "dev"]
    if not rows:
        parser.error("Tập dev trống.")
    if args.output.exists():
        parser.error("Tệp kết quả đã tồn tại. Hãy chọn tên mới.")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = Proofreader(args.checkpoint)
    predictions = [dict(r, prediction=model.correct(r["source"], r["lang"])) for r in rows]
    scores = {}
    for lang in sorted({r["lang"] for r in predictions}):
        group = [r for r in predictions if r["lang"] == lang]
        scores[lang] = {
            "mt5": summarize(group, "prediction"),
            "unchanged": summarize(group, "source"),
        }
    report = dict(checkpoint=str(args.checkpoint), data=str(args.data),
                  data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  scores=scores, predictions=predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
