# Generic vLLM measurement probe: one engine per process, then a list of timed phases.
# Phase wall-clock windows are written to a JSON file after every phase (atomic rename), so an
# interrupted run still leaves usable partial output. Power is sampled by the notebook, not here.
import json, math, os, random, statistics, sys, time, traceback

PROMPTS = [
    "Explain how a refrigerator keeps food cold.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "What are the main causes of inflation, and how do central banks respond?",
    "Describe the water cycle to a ten-year-old.",
    "Summarize the plot of a heist movie you would like to see.",
    "Give step-by-step instructions for making a cup of masala chai.",
    "Compare trains and airplanes for travelling 500 kilometres.",
    "Why do leaves change colour in autumn?",
    "Write a polite email asking a professor for a project extension.",
    "Explain what a hash table is and when to use one.",
    "List some tips for preparing for a job interview.",
    "Describe a busy market street in the early morning.",
    "How does a vaccine train the immune system?",
    "Write a poem about the monsoon arriving in a city.",
    "What is the difference between weather and climate?",
    "Explain recursion with a simple example in Python.",
    "Plan a three-day trip to a hill station on a student budget.",
    "Why is the sky blue during the day and red at sunset?",
    "Describe how a bill becomes a law in a parliamentary system.",
    "Explain gradient descent without using equations.",
    "Write a dialogue between a robot and a cat.",
    "What are good habits for writing clean code?",
    "How do solar panels convert sunlight into electricity?",
    "Tell the history of the printing press in a few paragraphs.",
    "Explain the rules of cricket to someone who has never watched it.",
    "Describe the taste of a mango to someone who has never had one.",
    "What should a beginner know before running a marathon?",
    "Explain how GPS works.",
    "Write a product description for a reusable water bottle.",
    "How does compound interest work?",
    "Explain what an operating system does.",
    "Describe a thunderstorm from the point of view of a tree.",
]
PASSAGE = ("Graphics processors were first built to draw triangles for video games, but their many simple cores "
           "turned out to be ideal for the dense matrix arithmetic inside neural networks. Training a large "
           "language model now takes thousands of these chips running for weeks, and serving the finished model "
           "to millions of users costs even more energy over its lifetime. Engineers therefore measure not only "
           "how fast a model answers, but how many joules each generated token consumes, and they look for "
           "software techniques that cut that number without hurting the quality of the answers.")
COPY_PROMPT = "Copy the following paragraph exactly, word for word.\n\nParagraph: " + PASSAGE + "\n\nCopy: "


def _lat_stats(lat):
    s = sorted(lat)
    return {"calls": len(lat), "call_s_mean": round(statistics.mean(lat), 4),
            "call_s_p50": round(s[len(s) // 2], 4), "call_s_p90": round(s[min(len(s) - 1, int(0.9 * len(s)))], 4)}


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
        nvtx = None
        if cfg.get("nvtx"):
            try:
                import torch
                nvtx = torch.cuda.nvtx
            except Exception:
                nvtx = None

        kw = dict(model=cfg["model"], dtype=cfg.get("dtype", "float16"), seed=0,
                  gpu_memory_utilization=cfg.get("gpu_mem", 0.85),
                  max_model_len=cfg.get("max_model_len", 4096),
                  enable_prefix_caching=False,   # every prefill must really be computed
                  disable_log_stats=False)       # needed for llm.get_metrics()
        kw.update(cfg.get("engine", {}))
        res["engine_kwargs"] = {k: v for k, v in kw.items() if k != "model"}
        res["events"]["load_start"] = time.time()
        llm = LLM(**kw)
        res["events"]["load_end"] = time.time()
        res["load_s"] = round(res["events"]["load_end"] - res["events"]["load_start"], 1)
        save()

        rng = random.Random(cfg.get("seed", 0))

        def rand_prompt(n):
            return TokensPrompt(prompt_token_ids=[rng.randint(1000, 30000) for _ in range(n)])

        def nat_prompts(b):
            k = rng.randrange(len(PROMPTS))
            return [PROMPTS[(k + i) % len(PROMPTS)] for i in range(b)]

        def metrics():
            m = {}
            try:
                for x in llm.get_metrics():
                    if "spec_decode" in x.name or "prefix_cache" in x.name:
                        v = getattr(x, "value", None)
                        m[x.name] = v if v is not None else getattr(x, "values", None)
            except Exception as e:
                m["error"] = repr(e)[:300]
            return m

        o = llm.generate(["Q: What is the capital of France?\nA:"],
                         SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=False)
        res["smoke_text"] = o[0].outputs[0].text
        if cfg.get("warmup", True):
            llm.generate(nat_prompts(16), SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True), use_tqdm=False)
            llm.generate([rand_prompt(512) for _ in range(4)], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
        res["events"]["warm_end"] = time.time()
        save()

        def run_calls(ph, call):
            lat, n, t_end = [], 0, time.time() + ph["secs"]
            while True:
                t = time.time()
                n += call(len(lat))
                lat.append(time.time() - t)
                if time.time() >= t_end or (ph.get("max_calls") and len(lat) >= ph["max_calls"]):
                    return lat, n

        for ph in cfg["phases"]:
            kind, name = ph["kind"], ph["name"]
            info = {"name": name, "kind": kind}
            pool = None
            if kind == "prefill":   # build prompts before the timed window
                pool = [[rand_prompt(ph["prompt_len"]) for _ in range(ph["batch"])] for _ in range(4)]
            if nvtx:
                nvtx.range_push(name)
            ts = time.time()
            if kind == "idle":
                time.sleep(ph["secs"])
            elif kind == "prefill":
                sp = SamplingParams(temperature=0.0, max_tokens=1)

                def call(i):
                    outs = llm.generate(pool[i % len(pool)], sp, use_tqdm=False)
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
                info.update(batch=ph["batch"], decode_len=D, output_tokens=n, **_lat_stats(lat),
                            tpot_ms=round(1000 * statistics.mean(lat) / D, 3))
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
            elif kind == "serve":   # fixed request set, natural-length greedy answers (no forced length)
                with open(ph["prompts_path"]) as f:
                    prompts = json.load(f)[: ph["n"]]
                sp = SamplingParams(temperature=0.0, max_tokens=ph["max_tokens"])
                B, lat, n, n_in, texts = ph["batch"], [], 0, 0, []
                for j in range(0, len(prompts), B):
                    t = time.time()
                    outs = llm.generate(prompts[j:j + B], sp, use_tqdm=False)
                    lat.append(time.time() - t)
                    n += sum(len(o.outputs[0].token_ids) for o in outs)
                    n_in += sum(len(o.prompt_token_ids) for o in outs)
                    if ph.get("keep_outputs"):
                        texts += [o.outputs[0].text for o in outs]
                info.update(batch=B, requests=len(prompts), output_tokens=n, input_tokens=n_in, **_lat_stats(lat))
                if texts:
                    info["outputs"] = texts[: ph["keep_outputs"]]
            elif kind == "copy":
                sp = SamplingParams(temperature=0.0, max_tokens=ph.get("decode_len", 200))

                def call(i):
                    outs = llm.generate([COPY_PROMPT], sp, use_tqdm=False)
                    return len(outs[0].outputs[0].token_ids)
                lat, n = run_calls(ph, call)
                info.update(batch=1, output_tokens=n, **_lat_stats(lat))
            te = time.time()
            if nvtx:
                nvtx.range_pop()
            info.update(t_start=ts, t_end=te, dur=round(te - ts, 3))
            if ph.get("metrics"):
                info["metrics"] = metrics()
            res["phases"].append(info)
            save()
            if cfg.get("gap_s"):
                time.sleep(cfg["gap_s"])
        try:
            res["kv_cache_dtype_effective"] = str(llm.llm_engine.vllm_config.cache_config.cache_dtype)
        except Exception:
            pass
        res["ok"] = True
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-2500:]
    save()


if __name__ == "__main__":
    main()
