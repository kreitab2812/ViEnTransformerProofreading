"""Evaluate the rule baseline and report scores by split, language, and error type."""

import argparse
import re
import json
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from rule_baseline import correct
from validate_data import read_data


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def edits(source: list[str], target: list[str]) -> set[tuple]:
    return {(i1, i2, tuple(target[j1:j2]))
            for op, i1, i2, j1, j2 in SequenceMatcher(a=source, b=target, autojunk=False).get_opcodes()
            if op != "equal"}


def f_beta(tp: int, fp: int, fn: int, beta: float = 0.5) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    beta2 = beta * beta
    fscore = (1 + beta2) * precision * recall / (beta2 * precision + recall) if precision + recall else 0.0
    return precision, recall, fscore


def score(rows: list[dict], lang: str, split: str, error: str) -> dict:
    selected = [r for r in rows if (r["lang"], r["split"], r["error"]) == (lang, split, error)]
    tp = fp = fn = exact = changed_clean = 0
    for row in selected:
        hyp = correct(row["source"], lang)
        exact += canonical(hyp) == canonical(row["target"])
        gold_edits = edits(tokens(row["source"]), tokens(row["target"]))
        predicted_edits = edits(tokens(row["source"]), tokens(hyp))
        tp += len(gold_edits & predicted_edits)
        fp += len(predicted_edits - gold_edits)
        fn += len(gold_edits - predicted_edits)
        changed_clean += error == "clean" and canonical(hyp) != canonical(row["source"])
    precision, recall, f05 = f_beta(tp, fp, fn)
    n = len(selected)
    return {"n": n, "exact_match": exact, "exact_match_pct": round(100 * exact / n, 2) if n else None,
            "edit_precision_pct": round(100 * precision, 2) if n else None,
            "edit_recall_pct": round(100 * recall, 2) if n else None,
            "edit_f0_5_pct": round(100 * f05, 2) if n else None,
            "clean_changed": changed_clean if error == "clean" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    rows = [r for path in args.files for r in read_data(path) if r["split"] in {"dev", "test"}]
    if not rows:
        parser.error("Không có dòng dev/test để đánh giá")
    report = {"method": "rule_baseline", "note": "Kết quả phụ thuộc vào các dòng dev/test được cung cấp.",
              "scores": {}}
    for lang in ("vi", "en"):
        for split in ("dev", "test"):
            types = sorted({r["error"] for r in rows if r["lang"] == lang and r["split"] == split})
            if types:
                report["scores"][f"{lang}:{split}"] = {
                    error: score(rows, lang, split, error) for error in types
                }
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(serialized + "\n")


if __name__ == "__main__":
    main()
