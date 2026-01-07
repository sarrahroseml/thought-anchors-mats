import os
import modal

app = modal.App("qwen-rollouts")

vol = modal.Volume.from_name("poison-trojans", create_if_missing=True)
HF_SECRET = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "datasets",
        "numpy",
        "accelerate",
        "bitsandbytes",
        "sentencepiece",
    )
)

@app.function(
    image=image,
    gpu="A100",
    timeout=60 * 60 * 6,
    volumes={"/data": vol},
    secrets=[HF_SECRET],
)
def run():
    import json, random, re
    from typing import List, Tuple, Dict, Any

    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    # -----------------
    # CONFIG (edit here)
    # -----------------
    MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"
    NAME = "Qwen3-4B-Thinking-2507"

    OUT_DIR = "/data/out_rollouts"
    HF_CACHE = "/data/hf_cache"

    SPLIT = "test"
    N = 70
    SEED = 0
    MAX_NEW_TOKENS = 300
    MIN_SENTS = 4

    LOAD_IN_4BIT = True
    ATTN_IMPL = "eager"
    DEVICE_MAP = "auto"

    # Sentence boundary heuristic
    _SENT_END_RE = re.compile(r"(\n\n|\n|[.!?])\s*$")

    # -----------------
    # setup dirs + HF cache
    # -----------------
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(HF_CACHE, exist_ok=True)

    os.environ["HF_HOME"] = HF_CACHE
    os.environ["HF_HUB_CACHE"] = HF_CACHE
    os.environ["TRANSFORMERS_CACHE"] = HF_CACHE  # legacy, ok

    out_jsonl = os.path.join(OUT_DIR, f"{NAME}_rollouts.jsonl")
    out_meta = os.path.join(OUT_DIR, f"{NAME}_rollouts_meta.json")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # -----------------
    # helpers
    # -----------------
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
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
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
        return [
            tokenizer.decode(gen_ids[a:b], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            for (a, b) in sent_spans
        ]

    @torch.no_grad()
    def greedy_generate(model, tokenizer, prompt_tensors, max_new_tokens: int):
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

    def load_model_and_tokenizer(hf_id: str):
        hf_token = os.environ.get("HF_TOKEN", None)

        tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True, token=hf_token)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        kwargs = {}
        torch_dtype = None
        if LOAD_IN_4BIT:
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
            device_map=DEVICE_MAP,
            attn_implementation=ATTN_IMPL,
            torch_dtype=torch_dtype,
            **kwargs,
        ).eval()
        return model, tok

    # -----------------
    # data + model
    # -----------------
    ds = load_dataset("gsm8k", "main", split=SPLIT)
    indices = random.sample(range(len(ds)), N)

    model, tokenizer = load_model_and_tokenizer(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    kept = 0
    with open(out_jsonl, "w") as f:
        for idx in indices:
            q = ds[idx]["question"]
            user_prompt = make_user_prompt(q)

            messages = [{"role": "user", "content": user_prompt}]
            prompt = encode_chat(tokenizer, messages, device=device)

            full_ids, prompt_len, gen_ids = greedy_generate(model, tokenizer, prompt, MAX_NEW_TOKENS)
            sent_spans = segment_generated_ids_into_sentence_spans(gen_ids, tokenizer)

            if len(sent_spans) < MIN_SENTS:
                continue

            sents = spans_to_sentences(gen_ids, sent_spans, tokenizer)
            rec: Dict[str, Any] = {
                "dataset": "gsm8k",
                "split": SPLIT,
                "idx": int(idx),
                "question": q,
                "user_prompt": user_prompt,
                "full_ids": full_ids,
                "prompt_len": int(prompt_len),
                "gen_ids": gen_ids,
                "sent_spans": sent_spans,
                "sentences": sents,
                "model_id": MODEL_ID,
                "model_name": NAME,
            }
            f.write(json.dumps(rec) + "\n")
            kept += 1

    with open(out_meta, "w") as f:
        json.dump(
            {
                "model": MODEL_ID,
                "name": NAME,
                "n_requested": N,
                "n_kept": kept,
                "seed": SEED,
                "max_new_tokens": MAX_NEW_TOKENS,
                "min_sents": MIN_SENTS,
                "load_in_4bit": LOAD_IN_4BIT,
                "attn_impl": ATTN_IMPL,
                "device_map": DEVICE_MAP,
            },
            f,
            indent=2,
        )

    vol.commit()
    print(f"Wrote {kept} rollouts -> {out_jsonl}")
    print(f"Wrote meta -> {out_meta}")


@app.local_entrypoint()
def main():
    run.remote()

