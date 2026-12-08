"""Chuan bi mot batch hieu dinh cho mT5."""

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from validate_data import read_data


def format_input(text, lang):
    return f"proofread {lang}: {text}"


def prepare_batch(rows, tokenizer):
    if not rows:
        raise ValueError("Batch cần ít nhất một câu.")

    sources = [format_input(row["source"], row["lang"]) for row in rows]
    targets = [row["target"] for row in rows]
    inputs = tokenizer(sources, padding=True, return_tensors="pt")
    targets_encoded = tokenizer(text_target=targets, padding=True, return_tensors="pt")

    # Bo qua phan dem cua dap an khi tinh loss.
    inputs["labels"] = targets_encoded.input_ids.masked_fill(
        targets_encoded.attention_mask == 0, -100
    )
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("tokenizer", help="Thư mục tokenizer hoặc tên checkpoint")
    args = parser.parse_args()

    rows = [row for row in read_data(args.data) if row["split"] == "train"]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False, legacy=True)
    batch = prepare_batch(rows, tokenizer)
    for name, tensor in batch.items():
        print(f"{name}: {tuple(tensor.shape)}")


if __name__ == "__main__":
    main()
