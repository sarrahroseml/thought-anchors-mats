import os, json, argparse
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


def sentence_avg_attention_matrix(attn_TT: np.ndarray, sent_spans: List[Tuple[int, int]]):
    S = len(sent_spans)
    avg_mat = np.full((S, S), np.nan, dtype=np.float32)
    for qi, (q0, q1) in enumerate(sent_spans):
        if q1 <= q0:
            continue
        for ki, (k0, k1) in enumerate(sent_spans):
            if k1 <= k0:
                continue
            region = attn_TT[q0:q1, k0:k1]
            if region.size:
                avg_mat[qi, ki] = float(np.mean(region))
    return avg_mat


def vertical_scores_repo_style(avg_mat: np.ndarray, proximity_ignore: int, score_type: str = "mean"):
    n = avg_mat.shape[0]
    m = avg_mat.copy()

    # later->earlier only
    trius = np.triu_indices_from(m, k=1)
    m[trius] = np.nan

    # ignore a diagonal band of trivial proximity
    trils = np.triu_indices_from(m, k=-proximity_ignore + 1)
    m[trils] = np.nan

    vert_scores = []
    for i in range(n):
        j = i + proximity_ignore
        vert_lines = m[j:, i]
        if score_type == "mean":
            vert_scores.append(np.nan if len(vert_lines) == 0 else float(np.nanmean(vert_lines)))
        elif score_type == "median":
            vert_scores.append(np.nan if len(vert_lines) == 0 else float(np.nanmedian(vert_lines)))
        else:
            raise ValueError(score_type)
    return np.array(vert_scores, dtype=np.float32)


@torch.no_grad()
def forward_attentions(model, full_ids: List[int], device: str):
    input_ids = torch.tensor([full_ids], device=device, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids, device=device)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
        use_cache=False,
    )
    return list(outputs.attentions)  # list[L] of (1,H,seq,seq)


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


def main(
    *,
    model: str,
    name: str,
    rollouts: str,
    receiver_mask: str,
    out_dir: str = "./mech_out",
    ignore_next_sents: int = 4,
    load_in_4bit: bool = False,
    attn_impl: str = "eager",
    device_map: str = "auto",
):
    """
    Modal-friendly entrypoint: pass args as keywords.
    Writes: {out_dir}/{name}_mech_scores.jsonl
    """
    os.makedirs(out_dir, exist_ok=True)
    out_jsonl = os.path.join(out_dir, f"{name}_mech_scores.jsonl")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    receiver_mask_LH = np.load(receiver_mask).astype(bool)  # (L,H)

    model_obj, _tok = load_model_and_tokenizer(
        model, load_in_4bit=load_in_4bit, attn_impl=attn_impl, device_map=device_map
    )

    n_written = 0
    with open(rollouts, "r") as fin, open(out_jsonl, "w") as fout:
        for line in fin:
            rec: Dict[str, Any] = json.loads(line)
            full_ids = rec["full_ids"]
            prompt_len = int(rec["prompt_len"])
            sent_spans = [tuple(x) for x in rec["sent_spans"]]
            S = len(sent_spans)

            attns = forward_attentions(model_obj, full_ids, device=device)
            L = len(attns)
            if receiver_mask_LH.shape[0] != L:
                raise ValueError(f"receiver_mask has L={receiver_mask_LH.shape[0]} but model has L={L}")

            per_layer_scores = []
            for l in range(L):
                head_idx = np.where(receiver_mask_LH[l])[0]
                if head_idx.size == 0:
                    per_layer_scores.append(np.full((S,), np.nan, dtype=np.float32))
                    continue

                attn = attns[l][0]  # (H, seq, seq)
                attn_gen = attn[:, prompt_len:, prompt_len:].detach().float().cpu().numpy()  # (H,T,T)

                scores_hs = []
                for h in head_idx.tolist():
                    avg_mat = sentence_avg_attention_matrix(attn_gen[h], sent_spans)  # (S,S)
                    vert = vertical_scores_repo_style(
                        avg_mat, proximity_ignore=ignore_next_sents, score_type="mean"
                    )  # (S,)
                    scores_hs.append(vert)

                scores_hs = np.stack(scores_hs, axis=0)  # (Hr,S)
                per_layer_scores.append(np.nanmean(scores_hs, axis=0).astype(np.float32))  # (S,)

            per_layer_scores = np.stack(per_layer_scores, axis=0)           # (L,S)
            mech_scores = np.nanmean(per_layer_scores, axis=0).astype(np.float32)  # (S,)

            out = {
                "idx": int(rec["idx"]),
                "question": rec["question"],
                "sentences": rec["sentences"],
                "mech_scores": mech_scores.tolist(),
                "ignore_next_sents": int(ignore_next_sents),
            }
            fout.write(json.dumps(out) + "\n")
            n_written += 1

    print(f"Wrote mechanistic per-sentence scores for {n_written} examples -> {out_jsonl}")
    return out_jsonl


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--receiver_mask", required=True)
    ap.add_argument("--out_dir", default="./mech_out")
    ap.add_argument("--ignore_next_sents", type=int, default=4)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--attn_impl", default="eager")
    ap.add_argument("--device_map", default="auto")
    args = ap.parse_args()

    main(
        model=args.model,
        name=args.name,
        rollouts=args.rollouts,
        receiver_mask=args.receiver_mask,
        out_dir=args.out_dir,
        ignore_next_sents=args.ignore_next_sents,
        load_in_4bit=args.load_in_4bit,
        attn_impl=args.attn_impl,
        device_map=args.device_map,
    )


if __name__ == "__main__":
    cli()
