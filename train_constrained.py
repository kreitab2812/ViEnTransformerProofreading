"""Tinh chinh mT5 tai cac vi tri co nhieu phuong an hieu dinh."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from transformers import set_seed

from edit_candidates import candidates, learn_edits, token_paths
from predict import Proofreader
from prepare_batch import prepare_batch
from validate_data import read_data, sentence_key


def training_examples(rows, edits, tokenizer):
    examples = []
    for row in rows:
        options = candidates(row["source"], edits[row["lang"]])
        if row["target"] not in options:
            raise ValueError(f"Không sinh được đáp án train cho {row['id']}")
        paths, tree = token_paths(tokenizer, options)
        target = paths[options.index(row["target"])]
        forks = []
        for pos, token in enumerate(target):
            allowed = sorted(tree[tuple(target[:pos])])
            if len(allowed) > 1:
                forks.append((pos, allowed, allowed.index(token)))
        if forks:
            examples.append((row, forks))
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", type=Path, default=Path("data/pilot.jsonl"))
    parser.add_argument("--extra", type=Path, nargs="+", default=[Path("data/stability_train.jsonl")])
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Cần số epoch dương và đường dẫn checkpoint mới.")
    pilot = read_data(args.pilot)
    extra = [row for path in args.extra for row in read_data(path)]
    held_out = {(r["lang"], sentence_key(r[k])) for r in pilot if r["split"] != "train"
                for k in ("source", "target")}
    for row in extra:
        if row["split"] != "train" or any((row["lang"], sentence_key(row[k])) in held_out
                                          for k in ("source", "target")):
            raise ValueError(f"Bản ghi bổ sung không hợp lệ: {row['id']}")
    rows = [r for r in pilot if r["split"] == "train"] + extra
    set_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    proofreader = Proofreader(args.base)
    model, tokenizer = proofreader.model, proofreader.tokenizer
    edits = learn_edits(rows)
    examples = training_examples(rows, edits, tokenizer)
    for layer in (model.get_input_embeddings(), model.get_output_embeddings()):
        layer.weight.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.00015)
    rng = random.Random(42)
    start = perf_counter()
    losses = []
    for epoch in range(args.epochs):
        # Tat dropout cho thu nghiem it du lieu; van tinh gradient.
        model.eval()
        rng.shuffle(examples)
        epoch_loss = 0
        for i in range(0, len(examples), 6):
            group = examples[i:i + 6]
            batch = prepare_batch([r for r, _ in group], tokenizer).to(proofreader.device)
            decoder_ids = model.prepare_decoder_input_ids_from_labels(labels=batch.pop("labels"))
            logits = model(**batch, decoder_input_ids=decoder_ids, use_cache=False).logits
            terms = []
            for index, (_, forks) in enumerate(group):
                for pos, allowed, answer in forks:
                    terms.append(-logits[index, pos, allowed].log_softmax(0)[answer])
            loss = torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Loss không hữu hạn.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(group)
        losses.append(epoch_loss / len(examples))
        print(f"Epoch {epoch+1}: {losses[-1]:.4f}", flush=True)
    seconds = perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        directory = Path(tmp) / "checkpoint"
        model.save_pretrained(directory)
        tokenizer.save_pretrained(directory)
        (directory/"edits.json").write_text(json.dumps(edits, ensure_ascii=False, indent=2), encoding="utf-8")
        config = dict(base=str(args.base), epochs=args.epochs, seed=42, lr=0.00015, batch_size=6,
                      optimizer="AdamW", dropout=False, examples=len(examples), train_rows=len(rows), loss=losses,
                      seconds=seconds, device=proofreader.device, gpu=torch.cuda.get_device_name()
                      if proofreader.device=="cuda" else None, data_sha256={
                          str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.pilot, *args.extra]})
        (directory/"run.json").write_text(json.dumps(config,indent=2))
        directory.rename(args.output)


if __name__ == "__main__":
    main()
