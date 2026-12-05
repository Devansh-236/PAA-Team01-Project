# vLLM measurement probe: one engine per process, then a list of timed phases.
# Phase wall-clock windows are written to a JSON file after every phase (atomic rename), so an interrupted run still
# leaves usable partial output. Power is sampled by the parent (common.run_probe), not here.
import json, math, os, random, statistics, sys, time, traceback

PROMPTS = [
    "Explain how a refrigerator keeps food cold.", "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "What are the main causes of inflation, and how do central banks respond?", "Describe the water cycle to a ten-year-old.",
    "Summarize the plot of a heist movie you would like to see.", "Give step-by-step instructions for making a cup of masala chai.",
    "Compare trains and airplanes for travelling 500 kilometres.", "Why do leaves change colour in autumn?",
    "Write a polite email asking a professor for a project extension.", "Explain what a hash table is and when to use one.",
    "List some tips for preparing for a job interview.", "Describe a busy market street in the early morning.",
    "How does a vaccine train the immune system?", "Write a poem about the monsoon arriving in a city.",
    "What is the difference between weather and climate?", "Explain recursion with a simple example in Python.",
]
METRIC_KEYS = ("spec_decode", "prefix_cache", "preempt")
SCALE = float(os.environ.get("PAA_TIME_SCALE", "1"))   # <1 only for local dry runs of the harness


def _lat_stats(lat):
    s = sorted(lat)
    return {"calls": len(lat), "call_s_mean": round(statistics.mean(lat), 4),
            "call_s_p50": round(s[len(s) // 2], 4), "call_s_p90": round(s[min(len(s) - 1, int(0.9 * len(s)))], 4)}


def _diff(a, b):
    out = {}
    for k, v in b.items():
        u = a.get(k)
        if isinstance(v, (int, float)) and isinstance(u, (int, float)):
            out[k] = v - u
        elif isinstance(v, list) and isinstance(u, list) and len(u) == len(v):
            out[k] = [y - x for x, y in zip(u, v)]
        else:
            out[k] = v
    return out


def windows(ids, B, L, seed):
    """B distinct windows of L tokens from the long text (distinct start offsets -> no shared prefix-cache blocks)."""
    span = len(ids) - L
    if span < B:
        raise ValueError(f"long text has {len(ids)} tokens; need > {L + B}")
    step = span // B
    shift = seed % max(1, step)   # different seeds -> different (still distinct) windows
    return [ids[i * step + shift: i * step + shift + L] for i in range(B)]


def main():
    with open(sys.argv[1]) as f:
        cfg = json.load(f)
    out_path = sys.argv[2]
    res = {"ok": False, "phases": [], "events": {}, "pid": os.getpid()}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, default=str)
        os.replace(tmp, out_path)

    try:
        import vllm
        from vllm import LLM, SamplingParams
        res["vllm_version"] = vllm.__version__
        try:
            from vllm.inputs import TokensPrompt
        except Exception:
            TokensPrompt = dict

        kw = dict(model=cfg["model"], dtype=cfg.get("dtype", "float16"), seed=0,
                  gpu_memory_utilization=cfg.get("gpu_mem", 0.90), max_model_len=cfg.get("max_model_len", 4096),
                  enable_prefix_caching=cfg.get("prefix_caching", False), disable_log_stats=False)
        kw.update(cfg.get("engine", {}))
        backend = cfg.get("attention_backend")
        res["events"]["load_start"] = time.time()
        # the attention backend is pinned the same way in every cell; newer vLLM releases changed how it is passed
        llm, how, errs = None, None, []
        for how in (["kwarg", "attention_config", "env"] if backend else ["none"]):
            k2 = dict(kw)
            if how == "kwarg":
                k2["attention_backend"] = backend
            elif how == "attention_config":
                k2["attention_config"] = {"backend": backend}
            elif how == "env":
                os.environ["VLLM_ATTENTION_BACKEND"] = backend
            try:
                llm = LLM(**k2)
                break
            except (TypeError, ValueError) as e:
                if how != "env" and ("attention_backend" in str(e) or "attention_config" in str(e) or "unexpected keyword" in str(e)):
                    errs.append(f"{how}: {e}"[:300])
                    continue
                raise
        res["backend_pin_method"], res["backend_pin_errors"] = how, errs
        res["engine_kwargs"] = {k: v for k, v in kw.items() if k != "model"}
        res["events"]["load_end"] = time.time()
        res["load_s"] = round(res["events"]["load_end"] - res["events"]["load_start"], 1)
        try:
            cc = llm.llm_engine.vllm_config.cache_config
            res["kv_cache_dtype_effective"] = str(cc.cache_dtype)
            res["num_gpu_blocks"], res["block_size"] = getattr(cc, "num_gpu_blocks", None), getattr(cc, "block_size", None)
        except Exception:
            pass
        save()

        rng = random.Random(cfg.get("seed", 0))
        long_ids = None

        def get_long():
            nonlocal long_ids
            if long_ids is None:
                with open(cfg["long_ids_path"]) as f:
                    long_ids = json.load(f)
            return long_ids

        def rand_prompt(n):
            return TokensPrompt(prompt_token_ids=[rng.randint(1000, 30000) for _ in range(n)])

        def nat_prompts(b):
            k = rng.randrange(len(PROMPTS))
            return [PROMPTS[(k + i) % len(PROMPTS)] for i in range(b)]

        def metrics():
            m = {}
            try:
                for x in llm.get_metrics():
                    if any(s in x.name for s in METRIC_KEYS):
                        v = getattr(x, "value", None)
                        m[x.name] = v if v is not None else getattr(x, "values", None)
            except Exception as e:
                m["error"] = repr(e)[:300]
            return m

        if cfg.get("calib_first"):
            # calculate_kv_scales derives the FP8 scales from the first forward pass: make it real code, not a 12-token smoke prompt
            first = get_long()[: int(cfg["calib_first"])]
            llm.generate([TokensPrompt(prompt_token_ids=first)], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
            res["calib_first_tokens"] = len(first)
        o = llm.generate(["Q: What is the capital of France?\nA:"], SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=False)
        res["smoke_text"] = o[0].outputs[0].text
        if cfg.get("warmup", True):
            llm.generate(nat_prompts(16), SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True), use_tqdm=False)
            llm.generate([rand_prompt(512) for _ in range(4)], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
        res["events"]["warm_end"] = time.time()
        save()

        def run_calls(ph, call):
            lat, n, t_end = [], 0, time.time() + ph["secs"] * SCALE
            while True:
                t = time.time()
                n += call(len(lat))
                lat.append(time.time() - t)
                if time.time() >= t_end or (ph.get("max_calls") and len(lat) >= ph["max_calls"]):
                    return lat, n

        nvtx = None
        if cfg.get("nvtx"):   # named ranges let Nsight Compute filter kernels by phase (--nvtx-include <name>/)
            try:
                import torch
                nvtx = torch.cuda.nvtx
            except ImportError:
                nvtx = None

        for ph in cfg["phases"]:
            kind, name = ph["kind"], ph["name"]
            info = {"name": name, "kind": kind}
            pool = None
            eprompts = None
            if ph.get("reset_prefix") and hasattr(llm, "reset_prefix_cache"):
                # Eval 3: several phases of one engine send the same prompts; start each from an empty prefix cache
                try:
                    info["prefix_reset"] = bool(llm.reset_prefix_cache())
                except Exception as e:
                    info["prefix_reset"] = f"failed: {type(e).__name__}"
            if kind == "edit":   # code-edit requests: [{"id", "prompt"}], natural-length greedy answers
                with open(ph["prompts_path"]) as f:
                    eprompts = json.load(f)[ph.get("start", 0): ph.get("start", 0) + ph["n"]]
                if ph.get("fill_first"):
                    # shared repository context: prefill it once (own phase) so the timed window reuses it from the prefix cache
                    m0, ts = metrics(), time.time()
                    o = llm.generate([eprompts[0]["prompt"]], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
                    te = time.time()
                    res["phases"].append({"name": name + "_fill", "kind": "prefill_long", "batch": 1,
                                          "prompt_tokens": len(o[0].prompt_token_ids), "t_start": ts, "t_end": te,
                                          "dur": round(te - ts, 3), "metrics_delta": _diff(m0, metrics())})
                    save()
                    time.sleep(cfg.get("gap_s", 0) * SCALE)
            if kind == "prefill":   # build prompts before the timed window
                pool = [[rand_prompt(ph["prompt_len"]) for _ in range(ph["batch"])] for _ in range(4)]
            if kind in ("ctx", "capacity"):
                ids = get_long()
                prompts = [TokensPrompt(prompt_token_ids=w) for w in windows(ids, ph["batch"], ph["ctx"], ph.get("seed", 0))]
            if kind == "ctx":
                # Fill: prefill the B long prompts once (its own phase = long-context prefill power). The decode phase then
                # re-submits the same prompts: with prefix caching on, their KV is reused, so that window is ~pure decode.
                m0, ts = metrics(), time.time()
                llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
                te = time.time()
                res["phases"].append({"name": name + "_fill", "kind": "prefill_long", "batch": ph["batch"], "ctx": ph["ctx"],
                                      "prompt_tokens": ph["batch"] * ph["ctx"], "t_start": ts, "t_end": te,
                                      "dur": round(te - ts, 3), "metrics_delta": _diff(m0, metrics())})
                save()
                time.sleep(cfg.get("gap_s", 0) * SCALE)
            if nvtx:   # opened after the fill, so profilers filtering on this range see only the timed window
                nvtx.range_push(name)
            m0 = metrics()
            ts = time.time()
            if kind == "idle":
                time.sleep(ph["secs"] * SCALE)
            elif kind == "prefill":
                sp = SamplingParams(temperature=0.0, max_tokens=1)

                def call(i):
                    # unique first token per call: with prefix caching on, re-sent prompts would be cache hits, not prefill
                    ps = [TokensPrompt(prompt_token_ids=[1000 + i % 29000] + p["prompt_token_ids"][1:]) for p in pool[i % len(pool)]]
                    outs = llm.generate(ps, sp, use_tqdm=False)
                    return sum(len(x.prompt_token_ids) for x in outs)
                lat, n = run_calls(ph, call)
                info.update(batch=ph["batch"], prompt_len=ph["prompt_len"], prompt_tokens=n, **_lat_stats(lat))
            elif kind == "decode":
                D = ph["decode_len"]
                sp = SamplingParams(temperature=0.0, max_tokens=D, ignore_eos=True)

                def call(i):
                    outs = llm.generate(nat_prompts(ph["batch"]), sp, use_tqdm=False)
                    return sum(len(x.outputs[0].token_ids) for x in outs)
                lat, n = run_calls(ph, call)
                info.update(batch=ph["batch"], decode_len=D, output_tokens=n, **_lat_stats(lat), tpot_ms=round(1000 * statistics.mean(lat) / D, 3))
            elif kind == "ctx":
                D = ph["decode_len"]
                sp = SamplingParams(temperature=0.0, max_tokens=D, ignore_eos=True)

                def call(i):
                    outs = llm.generate(prompts, sp, use_tqdm=False)
                    return sum(len(x.outputs[0].token_ids) for x in outs)
                lat, n = run_calls(ph, call)
                info.update(batch=ph["batch"], ctx=ph["ctx"], decode_len=D, output_tokens=n, **_lat_stats(lat),
                            tpot_ms=round(1000 * statistics.mean(lat) / D, 3))
            elif kind == "capacity":   # all requests submitted at once; end-to-end (prefill + decode), preemptions counted
                D = ph["decode_len"]
                outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=D, ignore_eos=True), use_tqdm=False)
                info.update(batch=ph["batch"], ctx=ph["ctx"], decode_len=D, output_tokens=sum(len(o.outputs[0].token_ids) for o in outs),
                            input_tokens=sum(len(o.prompt_token_ids) for o in outs))
            elif kind == "ppl":   # perplexity on fixed text chunks (quality reference)
                with open(ph["text_path"]) as f:
                    ids = llm.get_tokenizer().encode(f.read(), add_special_tokens=False)
                C = ph.get("chunk", 1024)
                chunks = [ids[i * C:(i + 1) * C] for i in range(min(ph.get("max_tokens", 65536) // C, len(ids) // C))]
                sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
                nll, n, B = 0.0, 0, ph.get("batch", 8)
                for j in range(0, len(chunks), B):
                    outs = llm.generate([TokensPrompt(prompt_token_ids=c) for c in chunks[j:j + B]], sp, use_tqdm=False)
                    for o, c in zip(outs, chunks[j:j + B]):
                        for pos in range(1, len(c)):
                            d = o.prompt_logprobs[pos]
                            if d and c[pos] in d:
                                nll -= d[c[pos]].logprob
                                n += 1
                info.update(ppl=round(math.exp(nll / n), 4) if n else None, ppl_tokens=n, prompt_tokens=len(chunks) * C, chunks=len(chunks))
            elif kind == "ppl_long":   # windows of W tokens ending at fixed anchors; NLL over the whole window and its last `tail` tokens
                ids = get_long()
                W, tail = ph["window"], ph.get("tail", 1024)
                sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
                nll, n, nll_t, n_t, per = 0.0, 0, 0.0, 0, []
                for a in ph["anchors"]:
                    c = ids[a - W:a]
                    o = llm.generate([TokensPrompt(prompt_token_ids=c)], sp, use_tqdm=False)[0]
                    w_nll, w_n = 0.0, 0
                    for pos in range(1, len(c)):
                        d = o.prompt_logprobs[pos]
                        if d and c[pos] in d:
                            lp = -d[c[pos]].logprob
                            w_nll += lp
                            w_n += 1
                            if pos >= len(c) - tail:
                                nll_t += lp
                                n_t += 1
                    nll += w_nll
                    n += w_n
                    per.append(round(math.exp(w_nll / w_n), 4) if w_n else None)
                info.update(window=W, tail=tail, windows=len(ph["anchors"]), ppl=round(math.exp(nll / n), 4) if n else None,
                            ppl_tail=round(math.exp(nll_t / n_t), 4) if n_t else None, ppl_per_window=per, prompt_tokens=n)
            elif kind == "serve":   # fixed request set, natural-length greedy answers (no forced length)
                with open(ph["prompts_path"]) as f:
                    sprompts = json.load(f)[ph.get("start", 0): ph.get("start", 0) + ph["n"]]
                sp = SamplingParams(temperature=0.0, max_tokens=ph["max_tokens"])
                B, lat, n, n_in, texts = ph["batch"], [], 0, 0, []
                for j in range(0, len(sprompts), B):
                    t = time.time()
                    outs = llm.generate(sprompts[j:j + B], sp, use_tqdm=False)
                    lat.append(time.time() - t)
                    n += sum(len(o.outputs[0].token_ids) for o in outs)
                    n_in += sum(len(o.prompt_token_ids) for o in outs)
                    if ph.get("keep_outputs"):
                        texts += [o.outputs[0].text for o in outs]
                info.update(batch=B, requests=len(sprompts), output_tokens=n, input_tokens=n_in, **_lat_stats(lat))
                if texts:
                    info["outputs"] = texts[: ph["keep_outputs"]]
            elif kind == "edit":
                sp = SamplingParams(temperature=0.0, max_tokens=ph["max_tokens"])
                B, lat, n, n_in, outs_by_id = ph["batch"], [], 0, 0, {}
                for j in range(0, len(eprompts), B):
                    chunk = eprompts[j:j + B]
                    t = time.time()
                    outs = llm.generate([e["prompt"] for e in chunk], sp, use_tqdm=False)
                    lat.append(time.time() - t)
                    n += sum(len(o.outputs[0].token_ids) for o in outs)
                    n_in += sum(len(o.prompt_token_ids) for o in outs)
                    if ph.get("keep_outputs"):
                        outs_by_id.update({str(e["id"]): o.outputs[0].text for e, o in zip(chunk, outs)})
                info.update(batch=B, requests=len(eprompts), output_tokens=n, input_tokens=n_in, **_lat_stats(lat))
                if outs_by_id:
                    info["outputs"] = outs_by_id
            te = time.time()
            if nvtx:
                nvtx.range_pop()
            info.update(t_start=ts, t_end=te, dur=round(te - ts, 3), metrics_delta=_diff(m0, metrics()))
            res["phases"].append(info)
            save()
            if cfg.get("gap_s"):
                time.sleep(cfg["gap_s"] * SCALE)
        res["ok"] = True
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-2500:]
    save()


if __name__ == "__main__":
    main()
