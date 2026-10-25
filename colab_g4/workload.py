# Builds the fixed inputs used by every stage (run once in stage 0, saved under /content/out/workload):
#   serve_prompts.json  128 Dolly-15k instructions in the model's chat template (natural-length answers)
#   wikitext2.txt       WikiText-2 test set (short-window perplexity reference)
#   long_ids.json       >= ~1M tokens of long-form book text (Project Gutenberg; WikiText-103 fallback) as token ids,
#                       used for the long-context decode windows and long-window perplexity
import json, random, re, sys, urllib.request
out_dir, model = sys.argv[1], sys.argv[2]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model)
info = {}


def chat(text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


from datasets import load_dataset
ds = load_dataset("databricks/databricks-dolly-15k", split="train")
rows = [r for r in ds if len(r["instruction"]) < 400 and len(r.get("context") or "") < 1500]
random.Random(0).shuffle(rows)
serve = [chat(r["instruction"] + (("\n\n" + r["context"]) if r.get("context") else "")) for r in rows[:128]]
json.dump(serve, open(f"{out_dir}/serve_prompts.json", "w"))
info["serve"] = {"source": "databricks/databricks-dolly-15k", "n": len(serve)}

w2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
open(f"{out_dir}/wikitext2.txt", "w").write("\n".join(w2["text"]))
info["wikitext2_chars"] = sum(len(t) for t in w2["text"])

BOOKS = {2600: "War and Peace", 2701: "Moby Dick", 1342: "Pride and Prejudice", 98: "A Tale of Two Cities", 1400: "Great Expectations"}
ids, used = [], []
for bid, title in BOOKS.items():
    try:
        req = urllib.request.Request(f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt", headers={"User-Agent": "Mozilla/5.0"})
        txt = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
        m = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", txt, re.S)
        body = (m.group(1) if m else txt).strip()
        t = tok.encode(body, add_special_tokens=False)
        ids += t
        used.append({"id": bid, "title": title, "tokens": len(t)})
    except Exception as e:
        used.append({"id": bid, "title": title, "error": repr(e)[:200]})
if len(ids) < 600_000:   # fallback: WikiText-103 (Wikipedia articles, concatenated)
    w103 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:30%]")
    t = tok.encode("\n".join(w103["text"]), add_special_tokens=False)
    ids += t[: 1_500_000 - len(ids)]
    used.append({"source": "wikitext-103-raw-v1 train", "tokens": len(t)})
json.dump(ids, open(f"{out_dir}/long_ids.json", "w"))
info["long_text"] = {"tokens": len(ids), "sources": used}
json.dump(info, open(f"{out_dir}/workload_info.json", "w"), indent=1)
print("WORKLOAD", json.dumps(info))
