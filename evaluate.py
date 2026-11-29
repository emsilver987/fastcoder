"""Score the test set and time E0, E1, E2, and E3.

E0 recomputes the whole prefix for every new token.
E1 keeps a KV cache, so each step only runs the new token.
E2 is E1 with the linear weights stored as int8.
E3 is E1 plus a small draft model that guesses k tokens at a time.

Greedy E0, E1, and E3 produce the same tokens, so they share one quality score.
E2 can differ, because the weights were rounded.

    python evaluate.py
    python evaluate.py --limit 50
"""

import argparse
import csv
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from generate import generate_e0, generate_e1, generate_e3, load_checkpoint
from quantize import quantize_model


def levenshtein(a, b):
    """Number of single-character edits to turn a into b.

    prev[j] is the distance between a[:i-1] and b[:j].
    cur[j] is the distance between a[:i] and b[:j].
    """
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev = list(range(len(b) + 1))
    for i in range(len(a)):
        cur = [i + 1]
        for j in range(len(b)):
            delete = prev[j + 1] + 1
            insert = cur[j] + 1
            replace = prev[j] + (a[i] != b[j])
            cur.append(min(delete, insert, replace))
        prev = cur
    return prev[-1]


def edit_similarity(pred, gold):
    """1 when the strings match, 0 when every character is wrong."""
    if len(pred) == 0 and len(gold) == 0:
        return 1.0
    distance = levenshtein(pred, gold)
    return 1.0 - distance / max(len(pred), len(gold))


def exact_match(pred, gold):
    return pred.rstrip() == gold.rstrip()


def check_metrics():
    """Small checks so a broken distance function fails immediately."""
    assert levenshtein("abc", "ab") == 1
    assert edit_similarity("abc", "abc") == 1.0
    assert abs(edit_similarity("abc", "ab") - (1 - 1 / 3)) < 1e-9
    assert exact_match("    return x  ", "    return x")
    assert not exact_match("    return x", "return x")


def load_functions(path, limit=None):
    codes = []
    with open(path) as f:
        for line in f:
            codes.append(json.loads(line)["code"])
            if limit is not None and len(codes) >= limit:
                break
    return codes


def line_examples(codes):
    """Each example is (first line, second line) of a function.

    The prompt includes the newline, so the model has to write line 2.
    Blank second lines are skipped.
    """
    pairs = []
    for code in codes:
        lines = code.splitlines()
        if len(lines) < 2:
            continue
        gold = lines[1].rstrip()
        if gold.strip() == "":
            continue
        prompt = lines[0] + "\n"
        pairs.append((prompt, gold))
    return pairs


def encode_functions(tok, codes, eot_id):
    sequences = []
    for code in codes:
        ids = tok.encode(code).ids
        ids.append(eot_id)
        sequences.append(ids)
    return sequences


@torch.no_grad()
def perplexity(model, sequences, block_size, batch_size=8):
    """exp(average next-token loss). Each token after the first is scored once.

    The model has no padding mask, so every row in a batch must be the same
    length. Windows are grouped by length before they are stacked.
    """
    windows_by_length = {}
    for seq in sequences:
        start = 0
        while start < len(seq) - 1:
            window = seq[start:start + block_size + 1]
            length = len(window)
            if length not in windows_by_length:
                windows_by_length[length] = []
            windows_by_length[length].append(window)
            start += block_size

    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    for windows in windows_by_length.values():
        for i in range(0, len(windows), batch_size):
            batch = windows[i:i + batch_size]
            tokens = torch.tensor(batch, dtype=torch.long, device=device)
            inputs = tokens[:, :-1]
            targets = tokens[:, 1:]
            logits, _, _ = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += loss.item()
            total_tokens += targets.numel()

    mean_loss = total_nll / total_tokens
    return math.exp(mean_loss), mean_loss, total_tokens


@torch.no_grad()
def generate_line(model, tok, prompt, max_new_tokens=48):
    """Greedy next line. Same cache loop as E1, but stop at the first newline."""
    prompt_ids = tok.encode(prompt).ids
    if len(prompt_ids) == 0:
        return ""

    idx = torch.tensor([prompt_ids])
    prompt_text = tok.decode(prompt_ids)
    block_size = model.config.block_size
    n_layer = model.config.n_layer
    cache = None

    for _ in range(max_new_tokens):
        # First token, or we slid past the context window: rebuild the cache.
        if cache is None or idx.size(1) > block_size:
            if idx.size(1) <= block_size:
                window = idx
            else:
                window = idx[:, -block_size:]
            logits, _, cache = model(window, kv_cache=[None] * n_layer)
        else:
            logits, _, cache = model(idx[:, -1:], kv_cache=cache)

        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, next_id), dim=1)

        full_text = tok.decode(idx[0].tolist())
        if full_text.startswith(prompt_text) and "\n" in full_text[len(prompt_text):]:
            return full_text[len(prompt_text):].split("\n", 1)[0]

    full_text = tok.decode(idx[0].tolist())
    if full_text.startswith(prompt_text):
        new_text = full_text[len(prompt_text):]
    else:
        new_text = tok.decode(idx[0, len(prompt_ids):].tolist())
    return new_text.split("\n", 1)[0]


def score_lines(model, tok, pairs, log_every=200):
    n_exact = 0
    similarity_sum = 0.0
    preds = []
    for i, (prompt, gold) in enumerate(pairs, 1):
        pred = generate_line(model, tok, prompt).rstrip()
        gold = gold.rstrip()
        preds.append(pred)
        if exact_match(pred, gold):
            n_exact += 1
        similarity_sum += edit_similarity(pred, gold)
        if log_every and i % log_every == 0:
            print(f"  lines {i}/{len(pairs)}  exact {n_exact / i:.3f}  edit {similarity_sum / i:.3f}", flush=True)
    n = len(pairs)
    return n_exact / n, similarity_sum / n, preds


def stored_bytes(model):
    """Bytes used by the weights. Tied tensors share one array, so count it once."""
    seen = set()
    total = 0
    tensors = list(model.parameters()) + list(model.buffers())
    for tensor in tensors:
        address = tensor.data_ptr()
        if address in seen:
            continue
        seen.add(address)
        total += tensor.numel() * tensor.element_size()
    return total


def cache_bytes(config, seq_len):
    """Bytes for one KV cache. Key and value, fp32, every layer.

    n_head * head_dim equals n_embd, so the width is just n_embd.
    """
    bytes_per_float = 4
    return 2 * config.n_layer * seq_len * config.n_embd * bytes_per_float


def prompt_tensors(tok, pairs, n, device):
    prompts = []
    for prompt, _gold in pairs:
        ids = tok.encode(prompt).ids
        if len(ids) == 0:
            continue
        prompts.append(torch.tensor([ids], device=device))
        if len(prompts) >= n:
            break
    return prompts


def time_generate(generate_fn, model, prompts, new_tokens):
    """Return (tokens per second, milliseconds per token).

    The first call is not timed. It warms up so the loop is the steady speed.
    """
    generate_fn(model, prompts[0], new_tokens, temperature=0)
    start = time.perf_counter()
    for prompt in prompts:
        generate_fn(model, prompt, new_tokens, temperature=0)
    seconds = time.perf_counter() - start
    n_tokens = len(prompts) * new_tokens
    return n_tokens / seconds, 1000.0 * seconds / n_tokens


def time_e3(target, draft, prompts, new_tokens, k):
    """Same timing as time_generate, plus how often the draft guess was kept."""
    generate_e3(target, draft, prompts[0], new_tokens, k=k)
    proposed = 0
    accepted = 0
    start = time.perf_counter()
    for prompt in prompts:
        _out, stats = generate_e3(target, draft, prompt, new_tokens, k=k)
        proposed += stats["proposed"]
        accepted += stats["accepted"]
    seconds = time.perf_counter() - start
    n_tokens = len(prompts) * new_tokens
    if proposed == 0:
        accept_rate = float("nan")
    else:
        accept_rate = accepted / proposed
    return n_tokens / seconds, 1000.0 * seconds / n_tokens, accept_rate


def result_row(engine, tokens_per_s, ms_per_token, weight_mb, cache_mb, ppl, exact, edit, accept_rate=""):
    if accept_rate == "":
        accept_text = ""
    else:
        accept_text = f"{accept_rate:.4f}"
    if cache_mb == 0:
        cache_text = "0"
    else:
        cache_text = f"{cache_mb:.3f}"
    return {
        "engine": engine,
        "tokens_per_s": f"{tokens_per_s:.2f}",
        "ms_per_token": f"{ms_per_token:.3f}",
        "weight_mb": f"{weight_mb:.3f}",
        "cache_mb": cache_text,
        "perplexity": f"{ppl:.4f}",
        "exact_match": f"{exact:.4f}",
        "edit_similarity": f"{edit:.4f}",
        "accept_rate": accept_text,
    }


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = [
        "engine",
        "tokens_per_s",
        "ms_per_token",
        "weight_mb",
        "cache_mb",
        "perplexity",
        "exact_match",
        "edit_similarity",
        "accept_rate",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def show(rows):
    header = (
        f"{'engine':<8} {'tok/s':>8} {'ms/tok':>8} {'wt MB':>8} "
        f"{'cache MB':>8} {'ppl':>8} {'exact':>8} {'edit':>8} {'accept':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        if row["accept_rate"] == "":
            accept = ""
        else:
            accept = f"{float(row['accept_rate']):.3f}"
        print(
            f"{row['engine']:<8} {float(row['tokens_per_s']):8.1f} {float(row['ms_per_token']):8.2f} "
            f"{float(row['weight_mb']):8.2f} {float(row['cache_mb']):8.2f} {float(row['perplexity']):8.2f} "
            f"{float(row['exact_match']):8.3f} {float(row['edit_similarity']):8.3f} {accept:>8}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--checkpoint", default="checkpoints/main_best.pt")
    parser.add_argument("--draft", default="checkpoints/draft_best.pt")
    parser.add_argument("--out", default="results/results.csv")
    parser.add_argument("--limit", type=int, help="max test functions (default: all)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--new-tokens", type=int, default=16, help="tokens generated for each timed prompt")
    parser.add_argument("--speed-n", type=int, default=8, help="prompts used for timing")
    parser.add_argument("--ks", default="1,2,4", help="draft guess lengths to time")
    args = parser.parse_args()

    ks = []
    for part in args.ks.split(","):
        part = part.strip()
        if part != "":
            ks.append(int(part))
    check_metrics()

    tok = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    codes = load_functions(os.path.join(args.data, "test_functions.jsonl"), args.limit)
    pairs = line_examples(codes)
    if len(pairs) == 0:
        raise SystemExit("no functions with a second line to score")
    print(f"{len(codes)} functions, {len(pairs)} next-line examples", flush=True)

    model = load_checkpoint(args.checkpoint)
    draft = load_checkpoint(args.draft)
    device = next(model.parameters()).device
    sequences = encode_functions(tok, codes, eot)

    print("perplexity fp32", flush=True)
    ppl_fp32, nll_fp32, n_tokens = perplexity(model, sequences, model.config.block_size, args.batch_size)
    print(f"  loss {nll_fp32:.3f}  ppl {ppl_fp32:.2f}  tokens {n_tokens:,}", flush=True)

    print("lines fp32", flush=True)
    em_fp32, es_fp32, preds_fp32 = score_lines(model, tok, pairs)
    print(f"  exact {em_fp32:.3f}  edit {es_fp32:.3f}", flush=True)

    prompts = prompt_tensors(tok, pairs, args.speed_n, device)
    sample = prompts[0]
    e0 = generate_e0(model, sample, 8, temperature=0)
    e1 = generate_e1(model, sample, 8, temperature=0)
    e3, _stats = generate_e3(model, draft, sample, 8, k=ks[-1])
    if not (torch.equal(e0, e1) and torch.equal(e1, e3)):
        raise SystemExit("E0, E1, and E3 disagreed on a timed prompt; quality cannot be shared")

    print("timing", flush=True)
    longest = 0
    for prompt in prompts:
        if prompt.size(1) > longest:
            longest = prompt.size(1)
    peak_seq = longest + args.new_tokens
    fp32_mb = stored_bytes(model) / 1e6
    draft_mb = stored_bytes(draft) / 1e6
    target_cache_mb = cache_bytes(model.config, peak_seq) / 1e6
    draft_cache_mb = cache_bytes(draft.config, peak_seq) / 1e6

    tok_s0, ms0 = time_generate(generate_e0, model, prompts, args.new_tokens)
    tok_s1, ms1 = time_generate(generate_e1, model, prompts, args.new_tokens)
    e3_times = []
    for k in ks:
        e3_times.append(time_e3(model, draft, prompts, args.new_tokens, k))

    print("int8", flush=True)
    quantized = quantize_model(model)
    ppl_int8, nll_int8, _ = perplexity(quantized, sequences, model.config.block_size, args.batch_size)
    print(f"  loss {nll_int8:.3f}  ppl {ppl_int8:.2f}", flush=True)
    print("lines int8", flush=True)
    em_int8, es_int8, preds_int8 = score_lines(quantized, tok, pairs)
    same = 0
    for fp32_line, int8_line in zip(preds_fp32, preds_int8):
        if fp32_line == int8_line:
            same += 1
    print(f"  exact {em_int8:.3f}  edit {es_int8:.3f}  identical to fp32 {same}/{len(pairs)}", flush=True)
    int8_mb = stored_bytes(quantized) / 1e6
    tok_s2, ms2 = time_generate(generate_e1, quantized, prompts, args.new_tokens)

    rows = [
        result_row("E0", tok_s0, ms0, fp32_mb, 0.0, ppl_fp32, em_fp32, es_fp32),
        result_row("E1", tok_s1, ms1, fp32_mb, target_cache_mb, ppl_fp32, em_fp32, es_fp32),
        result_row("E2", tok_s2, ms2, int8_mb, target_cache_mb, ppl_int8, em_int8, es_int8),
    ]
    for k, (tok_s, ms, rate) in zip(ks, e3_times):
        rows.append(result_row(
            f"E3-k{k}",
            tok_s,
            ms,
            fp32_mb + draft_mb,
            target_cache_mb + draft_cache_mb,
            ppl_fp32,
            em_fp32,
            es_fp32,
            rate,
        ))

    prompt, gold = pairs[0]
    print("example")
    print(prompt, end="")
    print(preds_fp32[0])
    print(f"gold: {gold}")
    print(f"edit similarity of that line: {edit_similarity(preds_fp32[0], gold):.3f}")

    write_csv(args.out, rows)
    print()
    show(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
