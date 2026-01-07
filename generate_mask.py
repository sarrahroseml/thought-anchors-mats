import numpy as np, json, os

mean_kurt_path = "/Users/sarrahrose/Downloads/x/.venv/poison_trojans/out_100/Gemma-3-4B-IT_mean_kurtosis_LxH.npy"
out_mask_path  = "/Users/sarrahrose/Downloads/x/.venv/poison_trojans/out_100/Gemma-3-4B-IT_receiver_mask_LH.npy"
out_thr_path   = "/Users/sarrahrose/Downloads/x/.venv/poison_trojans/out_100/Gemma-3-4B-IT_receiver_threshold.json"

RECEIVER_PERCENTILE = 99.0  # must match your original run
USE_PERCENTILE = True
ABS_KURT_THRESHOLD = 10.0

mean_kurt = np.load(mean_kurt_path)  # (L,H)

if USE_PERCENTILE:
    thr = float(np.nanpercentile(mean_kurt.reshape(-1), RECEIVER_PERCENTILE))
else:
    thr = float(ABS_KURT_THRESHOLD)

receiver_mask = (mean_kurt > thr) & np.isfinite(mean_kurt)

os.makedirs(os.path.dirname(out_mask_path), exist_ok=True)
np.save(out_mask_path, receiver_mask.astype(np.uint8))
with open(out_thr_path, "w") as f:
    json.dump(
        {"threshold": thr, "use_percentile": USE_PERCENTILE, "percentile": RECEIVER_PERCENTILE},
        f,
        indent=2,
    )

print("Saved:", out_mask_path)
print("Threshold:", thr, "Receiver heads:", int(receiver_mask.sum()))
