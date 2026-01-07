
#

# kurtosis_app.py
import modal
import os
from pathlib import Path

app = modal.App("behav-importance")

vol = modal.Volume.from_name("poison-trojans", create_if_missing=True)
LOCAL_DIR = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "datasets",
        "numpy",
        "pandas",
        "scipy",
        "accelerate",
        "bitsandbytes",
        "sentencepiece",
    )
).add_local_file(str(LOCAL_DIR / "run_behavioural.py"), remote_path="/root/run_behavioural.py")

HF_SECRET = modal.Secret.from_name("huggingface-secret")  

@app.function(
    image=image,
    gpu="A100",
    timeout=60 * 60 * 6,
    volumes={"/data": vol},
    secrets=[HF_SECRET],
)
def run():
    # Persisted dirs on the volume
    OUT_DIR = "/data/behav_out"
    HF_CACHE = "/data/hf_cache"
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(HF_CACHE, exist_ok=True)

    # HF cache + token
    os.environ["HF_HOME"] = HF_CACHE
    os.environ["HF_HUB_CACHE"] = HF_CACHE
    os.environ["TRANSFORMERS_CACHE"] = HF_CACHE  # ok; legacy
    # HF_TOKEN should be injected by secret; keep as-is

    from run_behavioural import main

    main(
        model="google/gemma-3-4b-it",
        name="Gemma-3-4B-IT",
        rollouts="/data/out_rollouts/Gemma-3-4B-IT_rollouts.jsonl",
        out_dir=OUT_DIR,
        K=20,
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=300,
        # Optional speed controls:
        top_m=8,
        mech_scores_jsonl="/data/mech_out_again/Gemma-3-4B-IT_mech_scores.jsonl",
        limit = 20
    )

    vol.commit()

@app.local_entrypoint()
def main():
    run.remote()
