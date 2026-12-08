"""Nap checkpoint da tinh chinh de hieu dinh tung cau."""

import argparse

import torch
from transformers import AutoTokenizer, MT5ForConditionalGeneration

from prepare_batch import format_input


class Proofreader:
    def __init__(self, checkpoint):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, legacy=True)
        self.model = MT5ForConditionalGeneration.from_pretrained(checkpoint).to(self.device).eval()

    @torch.inference_mode()
    def correct(self, text, lang):
        if lang not in ("vi", "en") or not text.strip():
            raise ValueError("Cần câu có nội dung và ngôn ngữ vi hoặc en.")
        batch = self.tokenizer(format_input(text, lang), return_tensors="pt").to(self.device)
        prediction = self.model.generate(**batch)
        return self.tokenizer.decode(prediction[0], skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("lang", choices=("vi", "en"))
    parser.add_argument("text")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(Proofreader(args.checkpoint).correct(args.text, args.lang))
