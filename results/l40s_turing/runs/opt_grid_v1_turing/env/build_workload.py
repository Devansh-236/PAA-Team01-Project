# Builds the fixed request sets used by every run: Dolly-15k instructions and ~3k-token WikiText summarisation prompts,
# both wrapped in the model's chat template. Prints one WORKLOAD {...} line.
import json, random, sys

cfg = json.load(open(sys.argv[1]))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(cfg["model"])


def chat(text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


info = {}
try:
    from datasets import load_dataset
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    rows = [r for r in ds if len(r["instruction"]) < 400 and len(r.get("context") or "") < 1500]
    random.Random(0).shuffle(rows)
    serve = [chat(r["instruction"] + (("\n\n" + r["context"]) if r.get("context") else "")) for r in rows[: cfg["n_serve"]]]
    info["serve_source"] = "databricks/databricks-dolly-15k"
except Exception as e:
    base = ["Explain how a refrigerator keeps food cold.", "Write a short story about a lighthouse keeper.",
            "What causes inflation and how do central banks respond?", "Describe the water cycle to a ten-year-old.",
            "Give step-by-step instructions for making tea.", "Explain recursion with a Python example.",
            "Compare trains and airplanes for a 500 km trip.", "Why is the sky blue?"]
    serve = [chat(base[i % len(base)]) for i in range(cfg["n_serve"])]
    info["serve_source"] = f"built-in fallback ({type(e).__name__})"
json.dump(serve, open(f"{cfg['out_dir']}/serve_prompts.json", "w"))

ids = tok.encode(open(cfg["text_path"]).read(), add_special_tokens=False)
L, longctx = cfg["longctx_tokens"], []
for i in range(cfg["n_longctx"]):
    if (i + 1) * L > len(ids):
        break
    longctx.append(chat("Summarize the following article in one paragraph.\n\n" + tok.decode(ids[i * L:(i + 1) * L])))
json.dump(longctx, open(f"{cfg['out_dir']}/longctx_prompts.json", "w"))
info.update(n_serve=len(serve), n_longctx=len(longctx), wikitext_tokens=len(ids))
print("WORKLOAD", json.dumps(info))
