"""Fixed-cohort decode benchmark on gsm8k chat prompts (data/gsm8k_prompts.json), DSv3 chat template.

B concurrent streaming /generate requests with real-text token prompts
(pooled_input_ids.npy rows), greedy, ignore_eos, fixed output length.
Steady-state metric: common window where every request is decoding
(from the last first-token time to the first last-token time); tokens in the
window are interpolated per request.  equivalent_step_ms = B / throughput.
"""
import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np
import requests


def one_request(url, ids, out_len, t0_barrier):
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": out_len, "temperature": 0.0, "ignore_eos": True},
        "stream": True,
    }
    events = []
    start = time.perf_counter()
    with requests.post(url + "/generate", json=payload, stream=True, timeout=1800) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if body == b"[DONE]":
                break
            msg = json.loads(body)
            now = time.perf_counter()
            events.append((now, int(msg["meta_info"]["completion_tokens"])))
            last_text = msg.get("output_ids") or msg.get("text")
    return start, events, last_text


def window_stats(results, batch):
    firsts = []
    lasts = []
    for start, ev, _ in results:
        ev = [e for e in ev if e[1] > 0]
        firsts.append(ev[0][0])
        lasts.append(ev[-1][0])
    w0, w1 = max(firsts), min(lasts)
    if w1 <= w0:
        return None
    tokens = 0.0
    for start, ev, _ in results:
        ev = [e for e in ev if e[1] > 0]
        ts = np.array([e[0] for e in ev])
        ks = np.array([e[1] for e in ev], dtype=float)
        tokens += np.interp(w1, ts, ks) - np.interp(w0, ts, ks)
    thr = tokens / (w1 - w0)
    return {"window_s": w1 - w0, "tokens": tokens, "tok_per_s": thr, "equivalent_step_ms": 1000.0 * batch / thr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:29280")
    ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "data" / "gsm8k_prompts.json"))
    ap.add_argument("--ds", default="gsm8k")
    ap.add_argument("--model", default="/raid/xutingz/models/DeepSeek-V3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", default="8,16,32")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-prompt-len", type=int, default=1024)
    ap.add_argument("--all-prompts", action="store_true")
    ap.add_argument("--prompt-length", type=int, default=32)
    ap.add_argument("--output-length", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    P = json.load(open(args.prompts))[args.ds]
    P = P if args.all_prompts else P[1::2]
    ids = [tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False), add_special_tokens=False) for p in P[:4096]]
    ids = [x for x in ids if len(x) <= args.max_prompt_len]
    assert all(isinstance(t, int) for t in ids[0]), ids[0][:5]
    print("prompts", len(ids), "tokens p50", int(np.median([len(x) for x in ids])), "max", max(len(x) for x in ids), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in [int(x) for x in args.batches.split(",")]:
        prompts = [ids[(args.offset + i) % len(ids)] for i in range(batch)]
        assert len(prompts) == batch
        for rep in range(args.repeats + 1):  # rep 0 = warmup for this batch size
            with concurrent.futures.ThreadPoolExecutor(batch) as ex:
                futs = [ex.submit(one_request, args.url, p, args.output_length, None) for p in prompts]
                results = [f.result() for f in futs]
            for _, ev, _ in results:
                assert ev and ev[-1][1] == args.output_length, ev[-1:]
            st = window_stats(results, batch)
            tpots = []
            for start, ev, _ in results:
                ev = [e for e in ev if e[1] > 0]
                if ev[-1][1] > ev[0][1]:
                    tpots.append((ev[-1][0] - ev[0][0]) / (ev[-1][1] - ev[0][1]))
            row = {"tag": args.tag, "batch": batch, "rep": rep, "warmup": rep == 0,
                   "prompt_length": args.prompt_length, "output_length": args.output_length,
                   "offset": args.offset, "window": st,
                   "tpot_ms_p50": 1000 * float(np.median(tpots)),
                   "outputs": [r[2] for r in results]}
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "outputs"}), flush=True)
    (out / f"bench_{args.tag or 'run'}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
