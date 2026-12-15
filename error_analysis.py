"""Tong hop loi theo nhom va loc ca vi du tu ket qua danh gia."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize


def canonical_text(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def _extract_digits(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*", text)


def _extract_title_words(text: str) -> list[str]:
    # Lay cac tu viet hoa chu cai dau (bo qua tu dau cau de giam nhieu)
    words = re.findall(r"\b[A-ZÀ-Ỹ][a-zà-ỹ]+\b", text)
    return words[1:] if len(words) > 1 else []


def analyze_predictions(predictions: list[dict]) -> dict:
    by_lang_error: dict[str, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"total": 0, "exact": 0, "changed": 0, "clean_total": 0, "clean_changed": 0})
    )
    cases = {
        "fixed_right": [],
        "clean_wrongly_changed": [],
        "missed_or_wrong": [],
        "digit_or_cap_changed": [],
    }

    for row in predictions:
        lang = row.get("lang", "unknown")
        err_type = row.get("error", "unknown")
        src = canonical_text(row["source"])
        tgt = canonical_text(row["target"])
        pred = canonical_text(row["prediction"])

        stat = by_lang_error[lang][err_type]
        stat["total"] += 1
        is_exact = pred == tgt
        is_changed = pred != src
        is_clean_gold = src == tgt

        if is_exact:
            stat["exact"] += 1
        if is_changed:
            stat["changed"] += 1
        if is_clean_gold:
            stat["clean_total"] += 1
            if is_changed:
                stat["clean_changed"] += 1

        item = {
            "id": row.get("id", ""),
            "lang": lang,
            "error": err_type,
            "source": src,
            "target": tgt,
            "prediction": pred,
        }

        if not is_clean_gold and is_exact:
            cases["fixed_right"].append(item)
        elif is_clean_gold and is_changed:
            cases["clean_wrongly_changed"].append(item)
        elif not is_exact:
            cases["missed_or_wrong"].append(item)

        if _extract_digits(src) != _extract_digits(pred) or _extract_title_words(src) != _extract_title_words(pred):
            cases["digit_or_cap_changed"].append(item)

    formatted_stats = {
        lang: {err: dict(metrics) for err, metrics in sorted(errs.items())}
        for lang, errs in sorted(by_lang_error.items())
    }
    return {"by_lang_error": formatted_stats, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_json", type=Path, help="File JSON xuất từ evaluate_dev.py")
    parser.add_argument("--out", type=Path, default=None, help="Tùy chọn lưu báo cáo phân tích ra JSON")
    args = parser.parse_args()

    payload = json.loads(args.eval_json.read_text(encoding="utf-8"))
    predictions = payload.get("predictions", [])
    report = analyze_predictions(predictions)

    print("=== THỐNG KÊ THEO NGÔN NGỮ & LOẠI LỖI ===")
    for lang, errs in report["by_lang_error"].items():
        print(f"\n[{lang}]")
        for err, m in errs.items():
            clean_ratio = f"{m['clean_changed']}/{m['clean_total']}" if m["clean_total"] else "0/0"
            print(
                f"  - {err:10s}: exact={m['exact']}/{m['total']} | "
                f"changed={m['changed']}/{m['total']} | clean_changed={clean_ratio}"
            )

    print("\n=== SỐ LƯỢNG CA VÍ DỤ TRÍCH XUẤT ===")
    for k, v in report["cases"].items():
        print(f"  - {k}: {len(v)} ca")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nĐã lưu báo cáo vào: {args.out}")


if __name__ == "__main__":
    main()