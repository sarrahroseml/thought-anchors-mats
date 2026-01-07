import modal
import os
from pathlib import Path

app = modal.App("mech-sentence-scores")

vol = modal.Volume.from_name("poison-trojans", create_if_missing=True)
LOCAL_DIR = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "datasets",
        "numpy",
        "scipy",
        "bitsandbytes",
        "sentencepiece",
    )
    .add_local_file(str(LOCAL_DIR / "run_mechanistic.py"), remote_path="/root/run_mechanistic.py")
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")

@app.function(
    image=image,
    gpu="A100",
    timeout=60 * 60 * 6,
    volumes={"/data": vol},
    secrets=[HF_SECRET],
)
def run():
    OUT_DIR = "/data/mech_out_again"
    HF_CACHE = "/data/hf_cache"
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(HF_CACHE, exist_ok=True)

    os.environ["HF_HOME"] = HF_CACHE
    os.environ["HF_HUB_CACHE"] = HF_CACHE
    os.environ["TRANSFORMERS_CACHE"] = HF_CACHE  # legacy ok

    from run_mechanistic import main

    # Example paths on your volume:
    # rollouts from run_rollouts.py:
    rollouts_path = "/data/out_rollouts/Gemma-3-4B-IT_rollouts.jsonl"
    # mask saved by kurtosis script:
    mask_path = "/data/out_100/Gemma-3-4B-IT_receiver_mask_LH.npy"

    main(
        model="google/gemma-3-4b-it",
        name="Gemma-3-4B-IT",
        rollouts=rollouts_path,
        receiver_mask=mask_path,
        out_dir=OUT_DIR,
        ignore_next_sents=4,
        load_in_4bit=False,   # match how you ran rollouts/attentions
        attn_impl="eager",
        device_map="auto",
    )

    vol.commit()

@app.local_entrypoint()
def main():
    run.remote()
