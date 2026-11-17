# Eval 2 code workloads (built once on the VM in stage 5p, saved under <out>/workload):
#   edit_problems.json       CanItEdit (nuprl/CanItEdit, 105 problems): id, before, after, tests, instruction (descriptive)
#   edit_prompts.json        [{"id", "prompt"}]  chat-templated edit request: instruction + full `before` file
#   edit_long_prompts.json   32 of them, each preceded by the SAME 16k-token "repository context" (CPython stdlib code),
#                            so after the first request the context is a prefix-cache hit (one repo, many edits)
#   code_long_ids.json       >= 1.2M token ids of CPython standard-library source (long-context decode + long-window PPL)
#   wikitext2.txt            WikiText-2 test set (short-window perplexity reference, as in Eval 1)
#   python workload_code.py <out_dir> <model>
import json, os, random, sys, sysconfig

EDIT_TEMPLATE = ("Edit the following Python file according to the instruction. Reply with the complete updated file in a "
                 "single ```python code block and nothing else.\n\nInstruction: {instruction}\n\n```python\n{before}\n```")
REPO_HEADER = "Repository context (other files in this project):\n\n"
LONG_CTX_TOKENS, N_LONG, CODE_TOKENS = 16000, 32, 1_500_000


def build_edit_prompt(instruction, before):
    return EDIT_TEMPLATE.format(instruction=instruction.strip(), before=before.rstrip("\n"))


def build_long_edit_prompt(context_text, instruction, before):
    return REPO_HEADER + context_text + "\n\n" + build_edit_prompt(instruction, before)


def long_context_text(ids, decode, n_tokens):
    return decode(ids[:n_tokens])


def stdlib_files():
    root = sysconfig.get_paths()["stdlib"]
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in ("test", "tests", "idlelib", "site-packages", "__pycache__", "lib2to3"))
        out += [os.path.join(d, f) for f in sorted(files) if f.endswith(".py")]
    return root, out


def main():
    out_dir, model = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(model)
    info = {"model_tokenizer": model}

    def chat(text):
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)

    ds = load_dataset("nuprl/CanItEdit", split="test")
    probs = [{"id": int(r["id"]), "name": r["name"], "before": r["before"], "after": r["after"], "tests": r["tests"],
              "instruction": r["instruction_descriptive"]} for r in ds]
    json.dump(probs, open(f"{out_dir}/edit_problems.json", "w"))
    prompts = [{"id": p["id"], "prompt": chat(build_edit_prompt(p["instruction"], p["before"]))} for p in probs]
    json.dump(prompts, open(f"{out_dir}/edit_prompts.json", "w"))
    lens = sorted(len(tok.encode(x["prompt"])) for x in prompts)
    info["edit"] = {"source": "nuprl/CanItEdit test", "n": len(prompts), "prompt_tokens_median": lens[len(lens) // 2],
                    "prompt_tokens_max": lens[-1]}

    root, files = stdlib_files()
    ids, used = [], 0
    for path in files:
        try:
            src = open(path, encoding="utf-8").read()
        except Exception:
            continue
        ids += tok.encode(f"# ===== file: {os.path.relpath(path, root)} =====\n{src}\n", add_special_tokens=False)
        used += 1
        if len(ids) >= CODE_TOKENS:
            break
    json.dump(ids, open(f"{out_dir}/code_long_ids.json", "w"))
    info["code_long"] = {"source": f"CPython stdlib {root}", "files": used, "tokens": len(ids)}

    ctx = long_context_text(ids, tok.decode, LONG_CTX_TOKENS)
    pick = sorted(random.Random(0).sample(range(len(probs)), N_LONG))
    longp = [{"id": probs[i]["id"], "prompt": chat(build_long_edit_prompt(ctx, probs[i]["instruction"], probs[i]["before"]))}
             for i in pick]
    json.dump(longp, open(f"{out_dir}/edit_long_prompts.json", "w"))
    info["edit_long"] = {"n": len(longp), "context_tokens": LONG_CTX_TOKENS,
                         "prompt_tokens_first": len(tok.encode(longp[0]["prompt"]))}

    w2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    open(f"{out_dir}/wikitext2.txt", "w").write("\n".join(w2["text"]))
    json.dump(info, open(f"{out_dir}/workload_code_info.json", "w"), indent=1)
    print("WORKLOAD", json.dumps(info))


if __name__ == "__main__":
    main()
