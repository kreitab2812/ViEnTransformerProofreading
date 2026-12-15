"""Tao diff va thong bao giu nguyen cho ket qua hieu dinh cau."""

from __future__ import annotations

import argparse
import difflib
import html
import json
from dataclasses import asdict, dataclass
from unicodedata import normalize

from predict import Proofreader

UNCHANGED_MESSAGE = "Không có đề xuất sửa"

ANSI_RED_DEL = "\033[31;4m"
ANSI_GREEN_INS = "\033[32;1m"
ANSI_RESET = "\033[0m"


@dataclass
class EditOp:
    tag: str  # "equal" | "replace" | "insert" | "delete"
    source_text: str
    target_text: str
    hint: str


def canonical_text(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def _classify_op(tag: str, src_tokens: list[str], tgt_tokens: list[str]) -> str:
    if tag == "equal":
        return "giữ nguyên"
    if tag == "insert":
        return "thêm từ/cụm từ"
    if tag == "delete":
        return "xóa từ/cụm từ"

    src_str = " ".join(src_tokens)
    tgt_str = " ".join(tgt_tokens)
    if len(src_tokens) == len(tgt_tokens) and canonical_text(src_str.lower()) != canonical_text(tgt_str.lower()):
        # Truong hop doi dau / loi go gan giong (vd: se -> se/se -> se, chek -> check)
        ratio = difflib.SequenceMatcher(None, src_str.lower(), tgt_str.lower()).ratio()
        if ratio >= 0.65:
            return "chính tả / dấu"
    if len(src_tokens) != len(tgt_tokens):
        return "cấu trúc / số lượng từ"
    return "ngữ pháp / từ vựng"


def build_diff(source: str, corrected: str) -> dict:
    src_norm = canonical_text(source)
    tgt_norm = canonical_text(corrected)

    if src_norm == tgt_norm:
        return {
            "changed": False,
            "message": UNCHANGED_MESSAGE,
            "source": source,
            "corrected": corrected,
            "ansi": UNCHANGED_MESSAGE,
            "html": f'<span class="no-edit">{html.escape(UNCHANGED_MESSAGE)}</span>',
            "ops": [],
        }

    src_tokens = src_norm.split(" ")
    tgt_tokens = tgt_norm.split(" ")
    matcher = difflib.SequenceMatcher(None, src_tokens, tgt_tokens, autojunk=False)

    ops: list[EditOp] = []
    ansi_parts: list[str] = []
    html_parts: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        s_seg = " ".join(src_tokens[i1:i2])
        t_seg = " ".join(tgt_tokens[j1:j2])
        hint = _classify_op(tag, src_tokens[i1:i2], tgt_tokens[j1:j2])
        ops.append(EditOp(tag=tag, source_text=s_seg, target_text=t_seg, hint=hint))

        if tag == "equal":
            ansi_parts.append(s_seg)
            html_parts.append(html.escape(s_seg))
        elif tag == "delete":
            ansi_parts.append(f"{ANSI_RED_DEL}[-{s_seg}-]{ANSI_RESET}")
            html_parts.append(f'<del class="err-del">{html.escape(s_seg)}</del>')
        elif tag == "insert":
            ansi_parts.append(f"{ANSI_GREEN_INS}[+{t_seg}+]{ANSI_RESET}")
            html_parts.append(f'<ins class="fix-ins">{html.escape(t_seg)}</ins>')
        elif tag == "replace":
            ansi_parts.append(f"{ANSI_RED_DEL}{s_seg}{ANSI_RESET} -> {ANSI_GREEN_INS}{t_seg}{ANSI_RESET}")
            html_parts.append(
                f'<span class="diff-replace">'
                f'<del class="err-del">{html.escape(s_seg)}</del> '
                f'<ins class="fix-ins">{html.escape(t_seg)}</ins>'
                f"</span>"
            )

    return {
        "changed": True,
        "message": "Có đề xuất sửa",
        "source": source,
        "corrected": corrected,
        "ansi": " ".join(ansi_parts),
        "html": " ".join(html_parts),
        "ops": [asdict(op) for op in ops],
    }


def format_correction_view(proofreader: Proofreader, text: str, lang: str, as_json: bool = False) -> str:
    corrected = proofreader.correct(text, lang)
    info = build_diff(text, corrected)
    if as_json:
        return json.dumps(info, ensure_ascii=False, indent=2)
    if not info["changed"]:
        return UNCHANGED_MESSAGE
    hints = ", ".join(sorted({op["hint"] for op in info["ops"] if op["tag"] != "equal"}))
    return f"Sửa: {corrected}\nDiff: {info['ansi']}\nGợi ý: {hints}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("lang", choices=("vi", "en"))
    parser.add_argument("text")
    parser.add_argument("--json", action="store_true", help="Xuất cấu trúc JSON gồm HTML và danh sách thao tác")
    args = parser.parse_args()

    reader = Proofreader(args.checkpoint)
    print(format_correction_view(reader, args.text, args.lang, as_json=args.json))


if __name__ == "__main__":
    main()