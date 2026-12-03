"""Train the main model, the draft model, or both.

Next-token cross-entropy on the token streams in data/. AdamW, a linear
warmup, then cosine decay. Checkpoints land in checkpoints/.

    python train.py
    python train.py --resume
    python train.py --which draft --epochs 2
"""

import argparse
import json
import math
import os
import signal
import time
from dataclasses import asdict

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig


def get_batch(data, block_size, batch_size):
    starts = np.random.randint(0, len(data) - block_size, size=(batch_size,))
    x = np.empty((batch_size, block_size), dtype=np.int64)
    y = np.empty((batch_size, block_size), dtype=np.int64)

    for row, start in enumerate(starts):
        window = np.asarray(data[start : start + block_size + 1], dtype=np.int64)
        x[row] = window[:-1]
        y[row] = window[1:]

    return torch.from_numpy(x), torch.from_numpy(y)


def learning_rate(step, total, warmup, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr

    progress = (step - warmup) / max(1, total - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))

    return min_lr + coeff * (max_lr - min_lr)


def make_optimizer(model, lr, weight_decay):
    # Decay matrices only. LayerNorm scales and biases are left alone.
    decay, nodecay = [], []
    for param in model.parameters():
        (decay if param.dim() >= 2 else nodecay).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


@torch.no_grad()
def evaluate(model, data, block_size, batch_size, batches, device):
    was_training = model.training
    model.eval()
    total = 0.0
    
    for _ in range(batches):
        x, y = get_batch(data, block_size, batch_size)
        _, loss, _ = model(x.to(device), y.to(device))
        total += loss.item()

    if was_training:
        model.train()

    return total / batches


def save_checkpoint(path, model, optim, step, val_loss, best_val):
    torch.save(
        {
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "step": step,
            "val_loss": val_loss,
            "best_val": best_val,
            "config": asdict(model.config),
        },
        path,
    )


def log_row(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def train_one(which, args, device):
    vocab = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json")).get_vocab_size()
    config = GPTConfig.main(vocab) if which == "main" else GPTConfig.draft(vocab)
    train_data = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
    tokens_per_step = args.batch_size * config.block_size
    steps = args.steps if args.steps is not None else math.ceil(args.epochs * len(train_data) / tokens_per_step)

    model = GPT(config).to(device)
    optim = make_optimizer(model, args.lr, args.weight_decay)
    os.makedirs(args.out, exist_ok=True)
    last_path = os.path.join(args.out, f"{which}.pt")
    best_path = os.path.join(args.out, f"{which}_best.pt")
    log_path = os.path.join(args.out, f"{which}_log.jsonl")

    start = 0
    best_val = float("inf")
    if args.resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        start = ckpt["step"]
        best_val = ckpt["best_val"]
        print(f"{which}: resuming at step {start}, best val {best_val:.3f}", flush=True)

    print(
        f"{which}: {model.num_parameters():,} params | {len(train_data):,} train tokens | "
        f"{steps} steps | batch {args.batch_size} | {tokens_per_step * steps / len(train_data):.2f} epochs",
        flush=True,
    )
    if start >= steps:
        print(f"{which}: checkpoint is already at step {start} of {steps}", flush=True)
        return

    if start == 0 and os.path.exists(log_path):
        os.remove(log_path)
    if start == 0:
        initial = evaluate(model, val_data, config.block_size, args.batch_size, args.eval_batches, device)
        print(f"{which} step 0 | val {initial:.3f}", flush=True)
        log_row(log_path, {"step": 0, "val_loss": initial})

    model.train()
    stop = False

    def request_stop(sig, frame):
        nonlocal stop
        if stop:
            raise KeyboardInterrupt
        stop = True
        print(f"\n{which}: finishing this step and saving", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    running = 0.0
    logged = 0
    t0 = time.perf_counter()
    last_val = None
    for step in range(start, steps):
        lr = learning_rate(step, steps, args.warmup, args.lr, args.min_lr)
        for group in optim.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, config.block_size, args.batch_size)
        _, loss, _ = model(x.to(device), y.to(device))
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"{which} step {step}: non-finite loss {loss.item()}")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()

        running += loss.item()
        logged += 1
        done = step + 1
        if done % args.log_every == 0:
            elapsed = time.perf_counter() - t0
            steps_run = done - start
            tok_s = steps_run * tokens_per_step / elapsed
            eta = (steps - done) / (steps_run / elapsed)
            avg = running / logged
            print(
                f"{which} step {done}/{steps} | train {avg:.3f} | lr {lr:.2e} | "
                f"{tok_s:.0f} tok/s | eta {eta / 60:.0f} min",
                flush=True,
            )
            log_row(log_path, {"step": done, "train_loss": avg, "lr": lr, "tok_s": tok_s})
            running = 0.0
            logged = 0

        if done % args.eval_every == 0 or done == steps or stop:
            last_val = evaluate(model, val_data, config.block_size, args.batch_size, args.eval_batches, device)
            print(f"{which} step {done} | val {last_val:.3f}", flush=True)
            log_row(log_path, {"step": done, "val_loss": last_val})
            save_checkpoint(last_path, model, optim, done, last_val, best_val)
            if last_val < best_val:
                best_val = last_val
                save_checkpoint(best_path, model, optim, done, last_val, best_val)
                # best_val in the last checkpoint should match what we just stored
                save_checkpoint(last_path, model, optim, done, last_val, best_val)
                print(f"{which}: new best, wrote {best_path}", flush=True)
        if stop:
            if done % args.eval_every != 0 and done != steps:
                save_checkpoint(last_path, model, optim, done, last_val, best_val)
            print(f"{which}: saved {last_path} at step {done}", flush=True)
            return

    print(f"{which}: done. last {last_path} | best val {best_val:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--which", choices=("main", "draft", "both"), default="both")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=float, default=2.0, help="passes over train.bin, ignored if --steps is set")
    p.add_argument("--steps", type=int, help="override --epochs with a fixed step count")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    which = ["main", "draft"] if args.which == "both" else [args.which]
    for name in which:
        train_one(name, args, device)


if __name__ == "__main__":
    main()
