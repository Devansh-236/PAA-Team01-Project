# Dry-run stand-in for vLLM: lets the whole harness run on a laptop without a GPU. NOT used on the VM.
# Env knobs: FAKE_VLLM_FAIL=<substring of the engine kwargs JSON> -> init raises RuntimeError; FAKE_VLLM_HANG=<substring> -> init hangs;
#            FAKE_VLLM_CALC_SCALES_IGNORED=1 -> warns that calculate_kv_scales is ignored;
#            FAKE_VLLM_CALC_SCALES_REJECT=1 -> init raises TypeError when calculate_kv_scales is passed.
import json, math, os, random, re, time

__version__ = "0.0-fake"
from .inputs import TokensPrompt  # noqa: F401  (re-export like vllm)

_SCALE = float(os.environ.get("PAA_TIME_SCALE", "1"))


class SamplingParams:
    def __init__(self, temperature=0.0, max_tokens=16, ignore_eos=False, prompt_logprobs=None, **kw):
        self.temperature, self.max_tokens, self.ignore_eos, self.prompt_logprobs = temperature, max_tokens, ignore_eos, prompt_logprobs


class _Metric:
    def __init__(self, name, value):
        self.name, self.value = name, value


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [1000 + (ord(c) % 2000) for c in text]


class _Logprob:
    def __init__(self, lp):
        self.logprob = lp


class _Completion:
    def __init__(self, text, n):
        self.text, self.token_ids = text, list(range(n))


class _Out:
    def __init__(self, prompt_ids, text, n, logprobs=None):
        self.prompt_token_ids, self.outputs, self.prompt_logprobs = prompt_ids, [_Completion(text, n)], logprobs


def _edit_answer(prompt):
    m = re.search(r"```python\n(.*?)```", prompt, re.S)
    return "```python\n" + (m.group(1) if m else "pass\n") + "```" if m else "Sure."


class LLM:
    def __init__(self, **kw):
        blob = json.dumps(kw, default=str)
        fail = os.environ.get("FAKE_VLLM_FAIL")
        if fail and fail in blob:
            raise RuntimeError(f"fake engine failure (FAKE_VLLM_FAIL={fail})")
        if os.environ.get("FAKE_VLLM_CALC_SCALES_REJECT") and "calculate_kv_scales" in kw:
            raise TypeError("unexpected keyword argument 'calculate_kv_scales'")
        hang = os.environ.get("FAKE_VLLM_HANG")
        if hang and hang in blob:
            time.sleep(10_000)
        if os.environ.get("FAKE_VLLM_CALC_SCALES_IGNORED") and "calculate_kv_scales" in kw:
            print("WARNING: calculate_kv_scales is deprecated and will be ignored", flush=True)
        self.seen = set()
        self.kw = kw
        self.spec = kw.get("speculative_config")
        self.m = {"vllm:spec_decode_num_accepted_tokens": 0, "vllm:spec_decode_num_draft_tokens": 0,
                  "vllm:spec_decode_num_drafts": 0, "vllm:prefix_cache_queries": 0, "vllm:prefix_cache_hits": 0}
        be = kw.get("attention_backend") or (kw.get("attention_config") or {}).get("backend") or "TRITON_ATTN"
        print(f"Using {be} backend.", flush=True)
        print("GPU KV cache size: 2,244,176 tokens", flush=True)

    def reset_prefix_cache(self):
        self.seen = set()
        return True

    def get_tokenizer(self):
        return _Tok()

    def get_metrics(self):
        return [_Metric(k, v) for k, v in self.m.items()]

    def generate(self, prompts, sp, use_tqdm=False):
        outs, toks = [], 0
        for p in prompts:
            if isinstance(p, dict):
                ids, text = list(p["prompt_token_ids"]), ""
            else:
                text = p
                ids = _Tok().encode(p)
            ans = _edit_answer(text) if text else "ok"
            n = sp.max_tokens if sp.ignore_eos else min(sp.max_tokens, max(1, len(ans) // 4))
            lp = None
            if sp.prompt_logprobs is not None:
                lp = [None] + [{t: _Logprob(-math.log(10.0))} for t in ids[1:]]
            outs.append(_Out(ids, ans, n, lp))
            toks += n
            self.m["vllm:prefix_cache_queries"] += len(ids)
            key = tuple(ids[:64])
            if self.kw.get("enable_prefix_caching") and key in self.seen:
                self.m["vllm:prefix_cache_hits"] += len(ids) - 16
            self.seen.add(key)
            if self.spec:
                k = int(self.spec.get("num_speculative_tokens", 2))
                drafts = max(1, n // (k + 1))
                self.m["vllm:spec_decode_num_drafts"] += drafts
                self.m["vllm:spec_decode_num_draft_tokens"] += drafts * k
                self.m["vllm:spec_decode_num_accepted_tokens"] += int(drafts * k * random.uniform(0.3, 0.8))
        time.sleep(max(0.03, 0.001 * toks * _SCALE))   # >= one 20 ms NVML sample per call
        return outs
