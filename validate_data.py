"""Đọc và kiểm tra tệp JSONL theo định dạng của data/pilot.jsonl."""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path


FIELDS = ("id", "group", "lang", "split", "error", "source", "target", "origin")
CHOICES = {
    "lang": ("vi", "en"),
    "split": ("train", "dev", "test"),
    "error": ("spelling", "grammar", "structure", "clean"),
}


def sentence_key(text):
    """Chỉ chuẩn hóa khi so trùng, giữ nguyên câu gốc trong dữ liệu trả về."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def read_data(path):
    """Trả về các bản ghi hợp lệ, hoặc báo vị trí lỗi đầu tiên."""
    rows = []
    id_lines = {}
    split_by_key = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_num, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}, dòng {line_num}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: JSON sai ở cột {exc.colno}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: cần một đối tượng JSON")
            for field in FIELDS:
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{location}: {field} phải là chuỗi có nội dung")
            for field, choices in CHOICES.items():
                if row[field] not in choices:
                    raise ValueError(f"{location}: {field} phải thuộc {', '.join(choices)}")

            same_sentence = sentence_key(row["source"]) == sentence_key(row["target"])
            if (row["error"] == "clean") != same_sentence:
                raise ValueError(
                    f"{location}: nhãn clean phải có source = target; bản ghi có lỗi phải có source khác target"
                )
            for field in ("source", "target"):
                text = row[field]
                if unicodedata.normalize("NFC", text) != text:
                    raise ValueError(f"{location}: {field} phải ở dạng Unicode NFC")
                if " ".join(text.split()) != text:
                    raise ValueError(f"{location}: {field} phải dùng khoảng trắng đơn, không có khoảng trắng đầu/cuối")

            record_id = row["id"]
            if record_id in id_lines:
                raise ValueError(f"{location}: id {record_id!r} đã có ở dòng {id_lines[record_id]}")
            id_lines[record_id] = line_num

            # Một câu có thể là đầu vào ở dòng này và đáp án ở dòng khác.
            keys = [("group", row["group"])]
            for field in ("source", "target"):
                keys.append((row["lang"], sentence_key(row[field])))
            for key in keys:
                split, first_line = split_by_key.setdefault(key, (row["split"], line_num))
                if split != row["split"]:
                    raise ValueError(
                        f"{location}: {key} trùng với dòng {first_line} "
                        f"giữa hai tập {split} và {row['split']}"
                    )
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: tệp không có bản ghi")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Đường dẫn tệp JSONL")
    args = parser.parse_args()
    try:
        rows = read_data(args.path)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    counts = Counter((r["lang"], r["split"]) for r in rows)
    print(f"Hợp lệ: {len(rows)} bản ghi")
    print("Ngôn ngữ    train    dev    test")
    for lang in CHOICES["lang"]:
        print(f"{lang:8} {counts[lang, 'train']:8} {counts[lang, 'dev']:6} {counts[lang, 'test']:7}")


if __name__ == "__main__":
    main()
