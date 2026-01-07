import os, re, json, math, argparse
from typing import List, Dict, Any, Tuple
from collections import Counter
import random

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

NUM_ONLY_RE = re.compile(r"^\s*\d+\.\s*$")

FINAL_RE = re.compile(r"Therefore,\s*the answer is\s*([\-]?\d+)\s*\.?", re.IGNORECASE)
INT_RE = re.compile(r"([\-]?\d+)")

def make_user_prompt(question: str) -> str:
    return (
        f"{question.strip()}\n\n"
        "Write your reasoning as numbered steps, one sentence per line.\n"
        "Finish with exactly: 'Therefore, the answer is <number>'."
    )

def _set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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

def extract_final_answer(text: str) -> str:
    m = FINAL_RE.search(text)
    if m:
        return m.group(1)
    # fallback: last integer anywhere
    ms = INT_RE.findall(text)
    return ms[-1] if ms else "<no_answer>"

@torch.no_grad()
@torch.no_grad()
def sample_rollout(
    model,
    tokenizer,
    user_prompt: str,
    prefix_sentences: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None,
    device: str,
) -> Tuple[str, str]:
    messages = [{"role": "user", "content": user_prompt}]
    if prefix_sentences:
        messages.append({"role": "assistant", "content": "\n".join(prefix_sentences).strip() + "\n"})
    prompt = encode_chat(tokenizer, messages, device=device)

    if seed is not None:
        _set_all_seeds(seed)

    out = model.generate(
        input_ids=prompt["input_ids"],
        attention_mask=prompt["attention_mask"],
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        # NOTE: no generator=
    )

    full = out[0].tolist()
    gen = full[int(prompt["input_ids"].shape[1]):]
    text = tokenizer.decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    ans = extract_final_answer(text)
    return text, ans

def dist_from_answers(ans_list: List[str]) -> Dict[str, float]:
    c = Counter(ans_list)
    total = sum(c.values())
    return {k: v / total for k, v in c.items()}

def kl_div(p: Dict[str, float], q: Dict[str, float], eps: float = 1e-9) -> float:
    # KL(p||q) with additive eps smoothing on the union support
    support = set(p.keys()) | set(q.keys())
    p_mass = {k: p.get(k, 0.0) + eps for k in support}
    q_mass = {k: q.get(k, 0.0) + eps for k in support}
    Zp = sum(p_mass.values())
    Zq = sum(q_mass.values())
    kl = 0.0
    for k in support:
        pk = p_mass[k] / Zp
        qk = q_mass[k] / Zq
        kl += pk * math.log(pk / qk)
    return float(kl)

def load_model_and_tokenizer(hf_id: str, load_in_4bit: bool, attn_impl: str, device_map: str):
    hf_token = os.environ.get("HF_TOKEN", None)
    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True, token=hf_token)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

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
    return model, tok

def run_behavioral(
    model: str,
    name: str,
    rollouts: str,
    out_dir: str = "./behav_out",
    K: int = 20,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_new_tokens: int = 300,
    seed: int = 0,
    load_in_4bit: bool = False,
    attn_impl: str = "eager",
    device_map: str = "auto",
    mech_scores_jsonl: str | None = None,
    top_m: int = 0,
    limit: int = 0,   # NEW: number of rollouts to process (first N lines)
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    out_jsonl = os.path.join(out_dir, f"{name}_behav_scores.jsonl")
    manifest_path = os.path.join(out_dir, f"{name}_behav_scores_manifest.json")  # NEW

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_obj, tokenizer = load_model_and_tokenizer(
        model, load_in_4bit=load_in_4bit, attn_impl=attn_impl, device_map=device_map
    )

    mech_map: Dict[int, List[float]] = {}
    if mech_scores_jsonl and top_m > 0:
        with open(mech_scores_jsonl, "r") as f:
            for line in f:
                r = json.loads(line)
                mech_map[int(r["idx"])] = r["mech_scores"]

    processed_idxs: List[int] = []   # NEW
    n_written = 0
    with open(rollouts, "r") as fin, open(out_jsonl, "w") as fout:
        for line_num, line in enumerate(fin):
            if limit > 0 and line_num >= limit:
                break

            rec: Dict[str, Any] = json.loads(line)
            idx = int(rec["idx"])
            processed_idxs.append(idx)  # NEW

            q = rec["question"]
            user_prompt = rec.get("user_prompt", make_user_prompt(q))
            sents: List[str] = rec["sentences"]
            S = len(sents)

            # choose sentence indices to score
            if top_m > 0 and idx in mech_map and len(mech_map[idx]) == S:
                mech_scores = np.array(mech_map[idx], dtype=np.float32)
                cand = np.argsort(-mech_scores)[:top_m].tolist()
                sent_indices = sorted(cand)
            else:
                sent_indices = list(range(S))

            behav_scores = [None] * S

            def clean_prefix(prefix: List[str]) -> List[str]:
                return [s for s in prefix if not NUM_ONLY_RE.match(s or "")]

            for i in sent_indices:
                prefix_A = clean_prefix(sents[: i + 1])
                prefix_B = clean_prefix(sents[: i])

                ans_A, ans_B = [], []
                for k in range(K):
                    seedA = seed + 100000 * idx + 1000 * i + 2 * k + 0
                    seedB = seed + 100000 * idx + 1000 * i + 2 * k + 1

                    _txtA, a = sample_rollout(
                        model_obj, tokenizer, user_prompt, prefix_A,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seedA,
                        device=device,
                    )
                    _txtB, b = sample_rollout(
                        model_obj, tokenizer, user_prompt, prefix_B,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seedB,
                        device=device,
                    )
                    ans_A.append(a)
                    ans_B.append(b)

                pA = dist_from_answers(ans_A)
                pB = dist_from_answers(ans_B)
                behav_scores[i] = kl_div(pA, pB, eps=1e-9)
            print(f"Just finished qn {n_written} ")
            out = {
                "idx": idx,
                "question": q,
                "user_prompt": user_prompt,
                "sentences": sents,
                "behav_scores": behav_scores,
                "K": K,
                "temperature": temperature,
                "top_p": top_p,
                "scored_sentence_indices": sent_indices,
            }
            fout.write(json.dumps(out) + "\n")
            fout.flush()  # helpful on Modal for partial progress
            n_written += 1

    with open(manifest_path, "w") as f:
        json.dump(
            {
                "model": model,
                "name": name,
                "rollouts": rollouts,
                "limit": limit,
                "n_written": n_written,
                "processed_idxs": processed_idxs,
                "K": K,
                "temperature": temperature,
                "top_p": top_p,
                "max_new_tokens": max_new_tokens,
                "top_m": top_m,
                "mech_scores_jsonl": mech_scores_jsonl,
            },
            f,
            indent=2,
        )

    print(f"Wrote behavioral KL scores for {n_written} examples -> {out_jsonl}")
    print(f"Wrote manifest -> {manifest_path}")
    return out_jsonl



def main(**kwargs):
    """
    Modal-friendly entrypoint:
      from run_behavioural import main
      main(model=..., name=..., rollouts=..., out_dir=..., ...)
    """
    return run_behavioral(**kwargs)


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out_dir", default="./behav_out")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--attn_impl", default="eager")
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--mech_scores_jsonl", default=None)
    ap.add_argument("--top_m", type=int, default=0, help="0 => all sentences; else top-m by mech score")
    ap.add_argument("--limit", type=int, default=0, help="0 => all rollouts; else process first N lines")

    args = ap.parse_args()

    run_behavioral(
        model=args.model,
        name=args.name,
        rollouts=args.rollouts,
        out_dir=args.out_dir,
        K=args.K,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        load_in_4bit=args.load_in_4bit,
        attn_impl=args.attn_impl,
        device_map=args.device_map,
        mech_scores_jsonl=args.mech_scores_jsonl,
        top_m=args.top_m,
        limit=args.limit,
    )


if __name__ == "__main__":
    main_cli()