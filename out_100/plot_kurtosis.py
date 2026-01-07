import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_receiver_summary(name, out_dir="."):
    layer_csv = f"{out_dir}/{name}_layer_summary.csv"
    kurt_npy  = f"{out_dir}/{name}_mean_kurtosis_LxH.npy"
    mask_npy  = f"{out_dir}/{name}_receiver_mask_LH.npy"  # if you saved it

    df = pd.read_csv(layer_csv)

    # Fig 1a: max kurtosis per layer
    plt.figure()
    plt.plot(df["layer"], df["max_kurtosis"])
    plt.xlabel("Layer")
    plt.ylabel("Max mean-kurtosis (over heads)")
    plt.title(f"{name}: max kurtosis per layer")
    plt.show()
    

    # Fig 1b: receiver head count per layer
    plt.figure()
    plt.bar(df["layer"], df["receiver_head_count"])
    plt.xlabel("Layer")
    plt.ylabel("# receiver heads")
    plt.title(f"{name}: receiver head count per layer")
    plt.show()

    # Fig 2: heatmap (optional)
    try:
        K = np.load(kurt_npy)  # (L,H)
        M = np.load(mask_npy).astype(bool)  # (L,H)
        plt.figure()
        plt.imshow(K, aspect="auto")
        plt.xlabel("Head")
        plt.ylabel("Layer")
        plt.title(f"{name}: mean kurtosis (L×H)")
        plt.colorbar()
        plt.show()

        # mask overlay (simple visualization)
        plt.figure()
        plt.imshow(M, aspect="auto")
        plt.xlabel("Head")
        plt.ylabel("Layer")
        plt.title(f"{name}: receiver mask (L×H)")
        plt.show()
    except FileNotFoundError:
        pass

plot_receiver_summary("Gemma-3-4B-IT")
plot_receiver_summary("Qwen3-4B-Thinking-2507")
