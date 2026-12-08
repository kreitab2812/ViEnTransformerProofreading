"""Nap checkpoint da tinh chinh de hieu dinh tung cau."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, MT5ForConditionalGeneration

from edit_candidates import candidates, token_paths
from prepare_batch import format_input


class Proofreader:
    def __init__(self, checkpoint):
        edits_path = Path(checkpoint) / "edits.json"
        self.edits = json.loads(edits_path.read_text()) if edits_path.is_file() else None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, legacy=True)
        self.model = MT5ForConditionalGeneration.from_pretrained(checkpoint).to(self.device).eval()

    @torch.inference_mode()
    def correct(self, text, lang):
        if lang not in ("vi", "en") or not text.strip():
            raise ValueError("Cần câu có nội dung và ngôn ngữ vi hoặc en.")
        batch = self.tokenizer(format_input(text, lang), return_tensors="pt").to(self.device)
        if self.edits is not None:
            options = candidates(text, self.edits[lang])
            if len(options) == 1:
                return text
            paths, tree = token_paths(self.tokenizer, options)
            def allowed_tokens(batch_id, prefix):
                return sorted(tree[tuple(prefix.tolist()[1:])])
            prediction = self.model.generate(**batch, prefix_allowed_tokens_fn=allowed_tokens,
                                             max_new_tokens=max(map(len, paths)), do_sample=False,
                                             num_beams=1)
            generated = prediction[0, 1:].tolist()
            return options[paths.index(generated)]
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
