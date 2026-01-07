import os, re, json, random, argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


_SENT_END_RE = re.compile(r"(\n\n|\n|[.!?])\s*$")

def make_user_prompt(question: str) -> str:
    return (
        f"{question.strip()}\n\n"
        "Write your reasoning as numbered steps, one sentence per line.\n"
        "Finish with exactly: 'Therefore, the answer is <number>'."
    )

def encode_chat(tokenizer, messages: List[Dict[str, str]], device: str):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        enc = tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
            return_dict=True,
        )
        input_ids = enc["input_ids"]
        attention_mask = enc.get("attention_mask", torch.ones_like(input_ids))
    else:
        # fallback: concatenate
        prompt = ""
        for m in messages:
            prompt += f"{m['role'].upper()}:\n{m['content']}\n\n"
        enc = tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"]
        attention_mask = enc.get("attention_mask", torch.ones_like(input_ids))

    return {"input_ids": input_ids.to(device), "attention_mask": attention_mask.to(device)}

def strip_trailing_special(gen_ids: List[int], pad_id: int, eos_id: int | None):
    while gen_ids and gen_ids[-1] == pad_id:
        gen_ids.pop()
    if eos_id is not None and eos_id in gen_ids:
        gen_ids = gen_ids[:gen_ids.index(eos_id)]
    return gen_ids

def segment_generated_ids_into_sentence_spans(gen_ids: List[int], tokenizer) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    start = 0
    buf = ""

    for i, tid in enumerate(gen_ids):
        piece = tokenizer.decode([tid], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        buf += piece
        if _SENT_END_RE.search(buf):
            end = i + 1
            if end > start:
                spans.append((start, end))
            start = end
            buf = ""

    if start < len(gen_ids):
        spans.append((start, len(gen_ids)))

    cleaned = []
    for (a, b) in spans:
        txt = tokenizer.decode(gen_ids[a:b], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if txt.strip():
            cleaned.append((a, b))
    return cleaned

def spans_to_sentences(gen_ids: List[int], sent_spans: List[Tuple[int, int]], tokenizer) -> List[str]:
    sents = []
    for (a, b) in sent_spans:
        sents.append(tokenizer.decode(gen_ids[a:b], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip())
    return sents

@torch.no_grad()
def greedy_generate(model, tokenizer, prompt_tensors: Dict[str, torch.Tensor], max_new_tokens: int):
    input_ids = prompt_tensors["input_ids"]
    attention_mask = prompt_tensors["attention_mask"]
    prompt_len = int(input_ids.shape[1])

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    full_ids = out[0].tolist()
    gen_ids = full_ids[prompt_len:]
    gen_ids = strip_trailing_special(gen_ids, tokenizer.pad_token_id, tokenizer.eos_token_id)
    return full_ids, prompt_len, gen_ids

def load_model_and_tokenizer(hf_id: str, load_in_4bit: bool, attn_impl: str, device_map: str):
    hf_token = os.environ.get("HF_TOKEN", None)
    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True, token=hf_token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {}
    torch_dtype = None
    if load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["quantization_config"] = bnb
    else:
        torch_dtype = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        token=hf_token,
        device_map=device_map,
        attn_implementation=attn_impl,
        torch_dtype=torch_dtype,
        **kwargs,
    ).eval()
    return model, tokenizer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id, e.g. google/gemma-3-4b-it")
    ap.add_argument("--name", required=True, help="Short name used in filenames")
    ap.add_argument("--out_dir", default="./cache_rollouts")
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--min_sents", type=int, default=4)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--attn_impl", default="eager")
    ap.add_argument("--device_map", default="auto")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_jsonl = os.path.join(args.out_dir, f"{args.name}_rollouts.jsonl")
    out_meta  = os.path.join(args.out_dir, f"{args.name}_rollouts_meta.json")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ds = load_dataset("gsm8k", "main", split=args.split)
    indices = random.sample(range(len(ds)), args.n)

    model, tokenizer = load_model_and_tokenizer(
        args.model, load_in_4bit=args.load_in_4bit, attn_impl=args.attn_impl, device_map=args.device_map
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"

    kept = 0
    with open(out_jsonl, "w") as f:
        for idx in indices:
            q = ds[idx]["question"]
            user_prompt = make_user_prompt(q)
            messages = [{"role": "user", "content": user_prompt}]
            prompt = encode_chat(tokenizer, messages, device=device)

            full_ids, prompt_len, gen_ids = greedy_generate(model, tokenizer, prompt, args.max_new_tokens)
            sent_spans = segment_generated_ids_into_sentence_spans(gen_ids, tokenizer)

            if len(sent_spans) < args.min_sents:
                continue

            sents = spans_to_sentences(gen_ids, sent_spans, tokenizer)
            rec: Dict[str, Any] = {
                "dataset": "gsm8k",
                "split": args.split,
                "idx": int(idx),
                "question": q,
                "user_prompt": user_prompt,
                "full_ids": full_ids,
                "prompt_len": int(prompt_len),
                "gen_ids": gen_ids,
                "sent_spans": sent_spans,
                "sentences": sents,
            }
            f.write(json.dumps(rec) + "\n")
            kept += 1

    with open(out_meta, "w") as f:
        json.dump(
            {
                "model": args.model,
                "name": args.name,
                "n_requested": args.n,
                "n_kept": kept,
                "seed": args.seed,
                "max_new_tokens": args.max_new_tokens,
                "min_sents": args.min_sents,
            },
            f,
            indent=2,
        )

    print(f"Wrote {kept} rollouts to {out_jsonl}")
    print(f"Wrote meta to {out_meta}")

if __name__ == "__main__":
    main()
