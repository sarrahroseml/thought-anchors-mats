import os
import re
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import kurtosis
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig




@dataclass
class ModelSpec:
    name: str
    hf_id: str
    load_in_4bit: bool = True
    attn_implementation: str = "eager"


MODEL_SPECS = [
    ModelSpec(name="Gemma-3-4B-IT", hf_id="google/gemma-3-4b-it", load_in_4bit=False),
    ModelSpec(name="Qwen3-4B-Thinking-2507", hf_id="Qwen/Qwen3-4B-Thinking-2507", load_in_4bit=True),
]

DATASET_NAME = ("gsm8k", "main")
SPLIT = "test"
N_PROBLEMS = 70
SEED = 0

MAX_NEW_TOKENS = 300  
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Receiver-head parameters
IGNORE_NEXT_SENTS = 4  
MIN_SENTS_FOR_KURT = 4
USE_PERCENTILE_THRESHOLD = True
RECEIVER_PERCENTILE = 99.0
ABS_KURT_THRESHOLD = 10.0  



FINAL_ANSWER_FORMAT = "Therefore, the answer is <number>."

def make_messages(question: str):
    """
    Formats question with instructions for CoT and how to present answer
    """
    user = (
    f"{question.strip()}\n\n"
    "Write your reasoning as numbered steps, one sentence per line.\n"
    "Finish with exactly: 'Therefore, the answer is <number>'."
    )
    return [{"role": "user", "content": user}]

def encode_prompt(tokenizer, question):
    """
    """
    messages = make_messages(question)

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
        # Fallback for non-chat tokenizers
        prompt = messages[0]["content"] + "\n"
        enc = tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"]
        attention_mask = enc.get("attention_mask", torch.ones_like(input_ids))

    return {"input_ids": input_ids.to(DEVICE), "attention_mask": attention_mask.to(DEVICE)}

def strip_trailing_special(gen_ids, pad_id, eos_id):
    # drop trailing pads
    while gen_ids and gen_ids[-1] == pad_id:
        gen_ids.pop()
    # optionally cut at first eos
    if eos_id is not None and eos_id in gen_ids:
        gen_ids = gen_ids[:gen_ids.index(eos_id)]
    return gen_ids


_SENT_END_RE = re.compile(r"(\n\n|\n|[.!?]|:\s*$)\s*$")

def segment_generated_ids_into_sentence_spans(
    gen_ids: List[int],
    tokenizer,
) -> List[Tuple[int, int]]:
    """
    Returns list of (start_token_idx, end_token_idx) spans over gen_ids.
    Sentence boundary heuristic: punctuation/newline at end of decoded buffer.
    """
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

    # Drop empty/whitespace-only sentences (rare but possible)
    cleaned = []
    for (a, b) in spans:
        txt = tokenizer.decode(gen_ids[a:b], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if txt.strip():
            cleaned.append((a, b))
    return cleaned


import numpy as np
from scipy import stats

def sentence_avg_attention_matrix(attn_TT: np.ndarray, sent_spans):
    """
    attn_TT: (T, T) attention for ONE head over generated tokens only.
    attn_TT[q,k] = how much attn token at position q (query) places on token at position k (key)
    sent_spans: token index ranges for each sentence
    S: num sentences
    Returns avg_mat: (S, S) where avg_mat[q_sent, k_sent] = mean attention from q-sentence to k-sentence.
    """
    S = len(sent_spans)
    avg_mat = np.full((S, S), np.nan, dtype=np.float32)
    for qi, (q0, q1) in enumerate(sent_spans):
        if q1 <= q0:
            continue
        for ki, (k0, k1) in enumerate(sent_spans):
            if k1 <= k0:
                continue
            # extract submatrix for each pair of sentences
            region = attn_TT[q0:q1, k0:k1]
            # average the region
            if region.size:
                avg_mat[qi, ki] = float(np.mean(region))
    return avg_mat

def vertical_scores_repo_style(avg_mat: np.ndarray, proximity_ignore: int, score_type: str = "mean"):
    """
    Matches thought-anchors whitebox-analyses/attention_analysis/attn_funcs.py:get_vertical_scores
    """
    n = avg_mat.shape[0]
    m = avg_mat.copy()

    # mask upper triangle to only look at later sentences attending to earlier sentences
    trius = np.triu_indices_from(m, k=1)
    m[trius] = np.nan

    # mask diagonal band up to proximity_ignore to prevent trivially causal relationships
    trils = np.triu_indices_from(m, k=-proximity_ignore + 1)
    m[trils] = np.nan

    vert_scores = []
    for i in range(n):
        j = i + proximity_ignore
        # looking at how much sentence j attends to sentence i 
        vert_lines = m[j:, i]
        # avg attention mass that sufficiently later sentences pay to sentence i
        if score_type == "mean":
            vert_scores.append(np.nan if len(vert_lines) == 0 else float(np.nanmean(vert_lines)))
        elif score_type == "median":
            vert_scores.append(np.nan if len(vert_lines) == 0 else float(np.nanmedian(vert_lines)))
        else:
            raise ValueError(score_type)
    return np.array(vert_scores, dtype=np.float32)

def kurtosis_per_head_from_scores(scores_hs: np.ndarray):
    """
    scores_hs: (H, S) vertical scores per head.
    Matches receiver_head_funcs.py:get_3d_ar_kurtosis settings.
    """
    return stats.kurtosis(scores_hs, axis=1, fisher=True, bias=True, nan_policy="omit").astype(np.float32)



@torch.no_grad()
def greedy_generate(model, tokenizer, prompt_tensors, max_new_tokens):
    input_ids = prompt_tensors["input_ids"]
    attention_mask = prompt_tensors["attention_mask"]
    prompt_len = int(input_ids.shape[1])
    pad_id = tokenizer.pad_token_id

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,   # <-- key change
        eos_token_id=tokenizer.eos_token_id,
        bad_words_ids=[[pad_id]],    
        use_cache=True,
        return_dict_in_generate=True,          # <-- add
        output_scores=True,                    # <-- add
    )

    full_ids = out.sequences[0].tolist()
    gen_ids = full_ids[prompt_len:]

    # IMPORTANT: strip trailing PADs (Gemma pads with 0)
    pad_id = tokenizer.pad_token_id
    while gen_ids and gen_ids[-1] == pad_id:
        gen_ids.pop()

    return full_ids, prompt_len, gen_ids, out


@torch.no_grad()
def forward_attentions(model, full_ids: List[int]) -> List[torch.Tensor]:
    """
    Returns list of attentions per layer.
    Each: (batch=1, heads, seq, seq)
    """
    input_ids = torch.tensor([full_ids], device=DEVICE, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids, device=DEVICE)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
        use_cache=False,
    )
    # outputs.attentions is a tuple length = n_layers
    return list(outputs.attentions)


def load_model_and_tokenizer(spec: ModelSpec):
    kwargs = {}
    hf_token = os.environ.get("HF_TOKEN", None)

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, use_fast=True, token=hf_token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if spec.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["quantization_config"] = bnb_config
        torch_dtype = None
    else:
        torch_dtype = torch.bfloat16  # or torch.float16 if bf16 unsupported

    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        token=hf_token,
        device_map="auto",
        attn_implementation=spec.attn_implementation,
        torch_dtype=torch_dtype,
        **kwargs,
    ).eval()

    return model, tokenizer


def main(out_dir: str = "./receiver_heads_out"):
    os.makedirs(out_dir, exist_ok=True)

    # Fix seeds for problem selection 
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_dataset(*DATASET_NAME, split=SPLIT)
    indices = random.sample(range(len(ds)), N_PROBLEMS)
    with open(os.path.join(out_dir, "gsm8k_indices.json"), "w") as f:
        json.dump(indices, f)

    all_model_summaries = []

    for spec in MODEL_SPECS:
        print(f"\n=== Loading {spec.name}: {spec.hf_id} ===")
        model, tokenizer = load_model_and_tokenizer(spec)
        print("pad_token_id", tokenizer.pad_token_id, "eos_token_id", tokenizer.eos_token_id)

        per_example_kurts = []  # list of (L, H) arrays (float32)

        for t, idx in enumerate(indices, start=1):
            
            ex = ds[idx]
            question = ex["question"]

            prompt = encode_prompt(tokenizer, question)
            if t == 1:
                print(tokenizer.decode(prompt["input_ids"][0], skip_special_tokens=False)[:500])
            full_ids, prompt_len, gen_ids, gen_out = greedy_generate(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS)

            if len(gen_out.scores) == 0:
                # generation completely skipped (no decoding steps happened)
                last = prompt["input_ids"][0, -10:].tolist()
                print("GENERATION SKIPPED. last prompt ids:", last)
                print("last prompt tokens:", tokenizer.convert_ids_to_tokens(last))
                continue

            if len(gen_ids) < 8:
                raw = tokenizer.decode(full_ids[prompt_len:prompt_len+30], skip_special_tokens=False)
                print(f"too short gen. first raw continuation: {raw!r}")
                continue
                        

            sent_spans = segment_generated_ids_into_sentence_spans(gen_ids, tokenizer)
            if len(sent_spans) < MIN_SENTS_FOR_KURT:
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                print(f"[{spec.name}] idx={idx} only {len(sent_spans)} sents. gen_len={len(gen_ids)}")
                print(repr(text[:400]))
                print("---")
                continue

            # Forward pass for attentions on the full sequence
            attentions = forward_attentions(model, full_ids)  # list length L
            L = len(attentions)

            # Compute kurtosis per head per layer for this example
            layer_kurts = []
            for l in range(L):
                attn = attentions[l][0]  # (H, seq, seq)
                attn_gen = attn[:, prompt_len:, prompt_len:].detach().float().cpu().numpy()  # (H, T, T)

                H = attn_gen.shape[0]
                S = len(sent_spans)
                vert_scores_hs = np.full((H, S), np.nan, dtype=np.float32)

                for h in range(H):
                    avg_mat = sentence_avg_attention_matrix(attn_gen[h], sent_spans)  # (S, S)
                    vert_scores_hs[h] = vertical_scores_repo_style(
                        avg_mat,
                        proximity_ignore=IGNORE_NEXT_SENTS, 
                        score_type="mean"
                    )

                kurts_h = kurtosis_per_head_from_scores(vert_scores_hs)  # (H,)
                layer_kurts.append(kurts_h)
            per_example_kurts.append(np.stack(layer_kurts, axis=0))

            if t % 10 == 0:
                print(f"[{spec.name}] processed {t}/{len(indices)}")

        
        if not per_example_kurts:
            print(f"[{spec.name}] No usable examples (too few sentences / missing attentions). Skipping.")
            continue

        K = np.stack(per_example_kurts, axis=0)  # (N_eff, L, H)
        mean_kurt = np.nanmean(K, axis=0)     # (L, H)

        # Thresholding for “receiver heads”
        if USE_PERCENTILE_THRESHOLD:
            thr = np.nanpercentile(mean_kurt.reshape(-1), RECEIVER_PERCENTILE)
        else:
            thr = ABS_KURT_THRESHOLD
        
        receiver_mask = (mean_kurt > thr) & np.isfinite(mean_kurt)

        np.save(os.path.join(out_dir, f"{spec.name}_receiver_mask_LH.npy"), receiver_mask.astype(np.uint8))

        # (optional) also save threshold used
        with open(os.path.join(out_dir, f"{spec.name}_receiver_threshold.json"), "w") as f:
            json.dump(
                {"threshold": float(thr), "use_percentile": USE_PERCENTILE_THRESHOLD, "percentile": RECEIVER_PERCENTILE},
                f,
                indent=2,
            )

        max_kurt_per_layer = np.nanmax(mean_kurt, axis=1)                 # (L,)
        receiver_count_per_layer = np.nansum(mean_kurt > thr, axis=1)     # (L,)

        # Save arrays
        np.save(os.path.join(out_dir, f"{spec.name}_mean_kurtosis_LxH.npy"), mean_kurt)
        pd.DataFrame({
            "layer": np.arange(mean_kurt.shape[0]),
            "max_kurtosis": max_kurt_per_layer,
            "receiver_head_count": receiver_count_per_layer,
        }).to_csv(os.path.join(out_dir, f"{spec.name}_layer_summary.csv"), index=False)

        all_model_summaries.append({
            "model": spec.name,
            "hf_id": spec.hf_id,
            "n_examples_used": int(K.shape[0]),
            "n_layers": int(mean_kurt.shape[0]),
            "n_heads": int(mean_kurt.shape[1]),
            "threshold": float(thr),
            "global_max_kurtosis": float(np.nanmax(max_kurt_per_layer)),
            "layer_of_global_max": int(np.nanargmax(max_kurt_per_layer)),
            "total_receiver_heads": int(np.nansum(mean_kurt > thr)),
        })

        # Free GPU memory before loading next big model
        del model
        torch.cuda.empty_cache()

    # Save summary table
    summary_df = pd.DataFrame(all_model_summaries)
    summary_df.to_csv(os.path.join(out_dir, "all_models_summary.csv"), index=False)




if __name__ == "__main__":
    main()
