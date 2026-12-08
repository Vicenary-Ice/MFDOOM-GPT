"""Train the model on doom_clean.txt and save the weights to doom_model.pt.

Run scraper.py, clean.py and tokenizer.py first. Then:

    python train.py

A GPU is strongly recommended. For a quick trial run on a CPU:

    python train.py --max-iters 200 --batch-size 16 --eval-iters 20
"""

import argparse
import json
import os
import sys

import torch

from model import GPTLanguageModel, block_size

# --- Training settings (the model size is set in model.py) ---
batch_size = 64
max_iters = 5000
eval_interval = 500     # how often to measure the loss and save
eval_iters = 200        # batches averaged for each loss measurement
learning_rate = 3e-4
dropout = 0.2
train_fraction = 0.9    # the rest is held out for validation

DATA_PATH = "doom_clean.txt"
VOCAB_PATH = "vocab.json"
MODEL_PATH = "doom_model.pt"
BACKUP_PATH = "doom_model.prev.pt"   # the previous run's model, kept when retraining


def parse_args():
    parser = argparse.ArgumentParser(description="Train the MFDOOM-GPT model.")
    parser.add_argument("--max-iters", type=int, default=max_iters)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--eval-interval", type=int, default=eval_interval)
    parser.add_argument("--eval-iters", type=int, default=eval_iters)
    parser.add_argument("--lr", type=float, default=learning_rate)
    return parser.parse_args()


def load_data():
    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        sys.exit(f"{DATA_PATH} not found. Run scraper.py and then clean.py first.")

    try:
        with open(VOCAB_PATH, "r") as f:
            vocab = json.load(f)
    except FileNotFoundError:
        sys.exit(f"{VOCAB_PATH} not found. Run tokenizer.py first.")

    stoi = vocab["stoi"]
    missing = sorted(set(text) - set(stoi))
    if missing:
        sys.exit(f"{VOCAB_PATH} is out of date: {len(missing)} characters in "
                 f"{DATA_PATH} are not in it. Run tokenizer.py again.")

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return data, vocab["vocab_size"]


def main():
    args = parse_args()
    torch.manual_seed(1337)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data, vocab_size = load_data()
    n = int(train_fraction * len(data))
    splits = {"train": data[:n], "val": data[n:]}
    if len(splits["val"]) <= block_size + 1:
        sys.exit(f"{DATA_PATH} is too small to train on: it has {len(data)} "
                 f"characters and needs more than {10 * (block_size + 2)}.")

    def get_batch(split):
        d = splits[split]
        ix = torch.randint(len(d) - block_size - 1, (args.batch_size,))
        x = torch.stack([d[i:i + block_size] for i in ix])
        y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    model = GPTLanguageModel(vocab_size, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}")
    print(f"Dataset: {len(data):,} characters, vocabulary of {vocab_size}")
    print(f"Model: {n_params / 1e6:.2f}M parameters")
    if device == 'cpu':
        print("No GPU found. Training on a CPU is very slow; see the top of "
              "this file for a quick trial run.")

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val = float('inf')

    def evaluate_and_save(step):
        nonlocal best_val
        losses = estimate_loss()
        line = f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        # Keep the weights with the lowest validation loss seen so far.
        # Nothing is saved at step 0, when the model is still untrained.
        if step > 0 and losses['val'] < best_val:
            if best_val == float('inf') and os.path.exists(MODEL_PATH):
                # First save of this run: keep the model from the previous run.
                os.replace(MODEL_PATH, BACKUP_PATH)
                print(f"Existing {MODEL_PATH} kept as {BACKUP_PATH}")
            best_val = losses['val']
            torch.save(model.state_dict(), MODEL_PATH)
            line += f"  (saved to {MODEL_PATH})"
        print(line)

    try:
        for step in range(args.max_iters):
            if step % args.eval_interval == 0:
                evaluate_and_save(step)
            xb, yb = get_batch("train")
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        evaluate_and_save(args.max_iters)
    except KeyboardInterrupt:
        print("\nStopped early.")

    if best_val == float('inf'):
        print(f"No weights were saved. The first save is at step {args.eval_interval}.")
    else:
        print(f"Done. Best val loss {best_val:.4f}; weights are in {MODEL_PATH}")


if __name__ == "__main__":
    main()
