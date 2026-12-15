"""Freeze or verify hashes and split assignments for canonical JSONL data."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from validate_data import read_data, sentence_key


def audit_files(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Load all files and reject cross-file ID, sentence, or group leakage."""
    rows: list[dict] = []
    file_rows = []
    ids: dict[str, str] = {}
    sentences: dict[tuple[str, str], tuple[str, str]] = {}
    groups: dict[str, tuple[str, str]] = {}
    for path in paths:
        current = read_data(path)
        file_rows.append({"path": path.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "records": len(current),
                          "counts": dict(sorted(Counter(f"{r['lang']}:{r['split']}" for r in current).items()))})
        for row in current:
            where = f"{path}:{row['id']}"
            if row["id"] in ids:
                raise ValueError(f"ID trùng giữa {ids[row['id']]} và {where}: {row['id']}")
            ids[row["id"]] = where
            prior_group = groups.get(row["group"])
            if prior_group and prior_group[0] != row["split"]:
                raise ValueError(f"group {row['group']} bị chia giữa {prior_group[0]} và {row['split']}")
            groups[row["group"]] = (row["split"], where)
            for field in ("source", "target"):
                key = (row["lang"], sentence_key(row[field]))
                prior = sentences.get(key)
                if prior and prior[0] != row["split"]:
                    raise ValueError(
                        f"Câu ở {where} trùng câu của {prior[1]} nhưng khác split "
                        f"({prior[0]} / {row['split']})"
                    )
                sentences[key] = (row["split"], where)
            rows.append(row)
    return rows, file_rows


def manifest_for(paths: list[Path]) -> dict:
    rows, files = audit_files(paths)
    counts = Counter(f"{r['lang']}:{r['split']}" for r in rows)
    return {"schema": "vien-proofreading-split-lock-v1", "records": len(rows),
            "counts": dict(sorted(counts.items())), "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="tạo manifest mới, không ghi đè")
    freeze.add_argument("output", type=Path)
    freeze.add_argument("files", type=Path, nargs="+")
    verify = sub.add_parser("verify", help="kiểm tra dữ liệu với manifest đã khóa")
    verify.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            if args.output.exists():
                raise ValueError(f"Manifest đã tồn tại: {args.output}; dùng verify hoặc chọn tên mới")
            doc = manifest_for(args.files)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(doc, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            print(f"Đã khóa {doc['records']} bản ghi trong {len(doc['files'])} tệp: {args.output}")
        else:
            expected = json.loads(args.manifest.read_text(encoding="utf-8"))
            if expected.get("schema") != "vien-proofreading-split-lock-v1":
                raise ValueError("Phiên bản manifest không được hỗ trợ")
            paths = [Path(item["path"]) for item in expected["files"]]
            actual = manifest_for(paths)
            if actual != expected:
                raise ValueError("Dữ liệu hoặc phân bố split khác manifest; không dùng làm kết quả đã khóa")
            print(f"Khớp manifest: {actual['records']} bản ghi, {len(actual['files'])} tệp")
            print(json.dumps(actual["counts"], ensure_ascii=False, indent=2))
    except (OSError, KeyError, json.JSONDecodeError, ValueError) as exc:
        parser.exit(1, f"Lỗi kiểm tra dữ liệu: {exc}\n")


if __name__ == "__main__":
    main()
