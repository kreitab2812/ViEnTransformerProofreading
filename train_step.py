"""Chay thu mot buoc hoac luu checkpoint sau mot epoch."""

import argparse
import hashlib
import json
import random
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

import torch
from transformers import Adafactor, AutoTokenizer, MT5ForConditionalGeneration, set_seed

from prepare_batch import prepare_batch
from validate_data import read_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--save-epoch", type=Path, metavar="DIR",
                        help="Huấn luyện một epoch rồi lưu vào thư mục mới")
    args = parser.parse_args()
    if args.save_epoch and args.save_epoch.exists():
        parser.error("Thư mục checkpoint đích đã tồn tại.")

    examples = {}
    training = [row for row in read_data(args.data) if row["split"] == "train"]
    for row in training:
        examples.setdefault(row["lang"], row)
    if set(examples) != {"vi", "en"}:
        parser.error("Cần ít nhất một câu train của mỗi ngôn ngữ.")

    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=False, legacy=True)
    rows = list(examples.values())
    if args.save_epoch:
        rows = random.Random(42).sample(training, len(training))
    model = MT5ForConditionalGeneration.from_pretrained(args.checkpoint).to(device)
    # Co dinh hai ma tran tu vung lon de giam bo nho cho lan chay thu.
    model.get_input_embeddings().weight.requires_grad_(False)
    model.get_output_embeddings().weight.requires_grad_(False)
    optimizer = Adafactor((p for p in model.parameters() if p.requires_grad),
                          lr=0.001, relative_step=False, scale_parameter=False)

    model.train()
    probe = model.encoder.block[0].layer[0].SelfAttention.q.weight
    before = probe.detach().clone()
    started = perf_counter()
    losses = []
    for start in range(0, len(rows), 2):
        batch = prepare_batch(rows[start:start + 2], tokenizer).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Loss không hữu hạn.")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    delta = (probe.detach() - before).abs().max().item()
    if not 0 < delta < float("inf"):
        raise RuntimeError("Bước cập nhật trọng số không hợp lệ.")

    seconds = perf_counter() - started
    print(f"{len(rows)} mẫu, {len(losses)} bước trên {device}, {seconds:.2f} s")
    print("Loss từng bước:", losses)
    print(f"Thay đổi lớn nhất của ma trận Q lớp encoder đầu: {delta:.6g}")

    if args.save_epoch:
        destination = args.save_epoch
        destination.parent.mkdir(parents=True, exist_ok=True)
        model.generation_config.max_new_tokens = 64
        run = dict(base=str(args.checkpoint), data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                   seed=42, batch_size=2, epochs=1, optimizer="Adafactor", lr=0.001,
                   frozen=["shared", "lm_head"], train_ids=[r["id"] for r in rows],
                   losses=losses, seconds=seconds, device=device,
                   gpu=torch.cuda.get_device_name() if device == "cuda" else None)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            (checkpoint / "run.json").write_text(json.dumps(run, indent=2) + "\n")
            checkpoint.rename(destination)
        print("Đã lưu:", destination)


if __name__ == "__main__":
    main()
