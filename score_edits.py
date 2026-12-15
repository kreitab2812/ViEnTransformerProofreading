import argparse
import difflib
import json
import re
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize


def canonical(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", canonical(text).lower(), flags=re.UNICODE)


def extract_edits(source: str, target: str) -> set[tuple[int, int, tuple[str, ...], tuple[str, ...]]]:
    src_toks = tokenize(source)
    tgt_toks = tokenize(target)
    matcher = difflib.SequenceMatcher(None, src_toks, tgt_toks)
    edits: set[tuple[int, int, tuple[str, ...], tuple[str, ...]]] = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits.add((i1, i2, tuple(src_toks[i1:i2]), tuple(tgt_toks[j1:j2])))
    return edits


def compute_prf(tp: int, fp: int, fn: int, beta: float = 0.5) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    b2 = beta * beta
    denom = b2 * precision + recall
    f_score = ((1 + b2) * precision * recall / denom) if denom > 0 else 0.0
    return precision, recall, f_score


def load_predictions(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("predictions"), list):
        return data["predictions"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Không tìm thấy danh sách 'predictions' trong {path}")


def score_predictions(rows: list[dict]) -> dict:
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "rows": 0})
    clean_total = 0
    clean_changed = 0

    for row in rows:
        src = canonical(str(row.get("source", "")))
        gold = canonical(str(row.get("target", "")))
        pred = canonical(str(row.get("prediction", "")))
        lang = str(row.get("lang", "unknown"))

        is_clean = src == gold
        err_type = str(row.get("error_type") or ("clean" if is_clean else "edited"))

        gold_edits = extract_edits(src, gold)
        pred_edits = extract_edits(src, pred)

        tp = len(gold_edits & pred_edits)
        fp = len(pred_edits - gold_edits)
        fn = len(gold_edits - pred_edits)

        for key in ("ALL", f"lang:{lang}", f"type:{err_type}"):
            stats[key]["tp"] += tp
            stats[key]["fp"] += fp
            stats[key]["fn"] += fn
            stats[key]["rows"] += 1

        if is_clean:
            clean_total += 1
            if pred != src:
                clean_changed += 1

    metrics: dict[str, dict] = {}
    for key, s in sorted(stats.items()):
        p, r, f05 = compute_prf(s["tp"], s["fp"], s["fn"], beta=0.5)
        metrics[key] = {
            "rows": s["rows"],
            "tp": s["tp"],
            "fp": s["fp"],
            "fn": s["fn"],
            "precision": round(p * 100, 2),
            "recall": round(r * 100, 2),
            "f0_5": round(f05 * 100, 2),
        }

    clean_rate = round((clean_changed / clean_total) * 100, 2) if clean_total > 0 else 0.0
    return {
        "metrics": metrics,
        "clean_summary": {
            "clean_total": clean_total,
            "clean_changed": clean_changed,
            "clean_changed_rate": clean_rate,
        },
    }


def format_markdown(summary: dict) -> str:
    lines = [
        "| Nhóm | Số câu | TP | FP | FN | Precision (%) | Recall (%) | F0.5 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, m in summary["metrics"].items():
        lines.append(
            f"| {group} | {m['rows']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.2f} | {m['recall']:.2f} | {m['f0_5']:.2f} |"
        )
    cs = summary["clean_summary"]
    lines.append("")
    lines.append(
        f"- **Câu đúng bị sửa nhầm:** {cs['clean_changed']}/{cs['clean_total']} ({cs['clean_changed_rate']:.2f}%)"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_json", type=Path, help="File JSON do evaluate_dev.py tạo ra")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    rows = load_predictions(args.eval_json)
    summary = score_predictions(rows)
    md = format_markdown(summary)
    print(md)

    if args.out_json:
        args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        args.out_md.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()