# src/compare_models.py
import os
import json
import pandas as pd
import matplotlib.pyplot as plt

# Default directories
ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "models"

# Auto-detect paths safely
def find_file(filename, search_dirs):
    """Return the first existing path for a given filename from list of directories."""
    for d in search_dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None

def save_plot(fig, name):
    """Save plots neatly into artifacts directory."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    path = os.path.join(ARTIFACTS_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    print(f"✅ Saved plot → {path}")

def main():
    # --- Locate baseline results ---
    baseline_path = find_file("baseline_results.csv", [MODELS_DIR, ARTIFACTS_DIR])
    if not baseline_path:
        raise FileNotFoundError("❌ baseline_results.csv not found! Run src.baseline first.")
    
    # --- Locate DL metrics ---
    dl_metrics_path = find_file("dl_metrics.json", [ARTIFACTS_DIR, MODELS_DIR])
    if not dl_metrics_path:
        raise FileNotFoundError("❌ dl_metrics.json not found! Run src.evaluate first.")

    print(f"📂 Using baseline file: {baseline_path}")
    print(f"📂 Using DL metrics file: {dl_metrics_path}")

    # --- Load Baseline Results ---
    df_base = pd.read_csv(baseline_path)

    # --- Load DL Metrics ---
    with open(dl_metrics_path, "r") as f:
        dl_data = json.load(f)
    df_dl = pd.DataFrame([dl_data])

    # --- Combine both results ---
    df_combined = pd.concat([df_base, df_dl], ignore_index=True)
    print("\n📊 Combined Model Results:")
    print(df_combined)

    # --- Save combined results ---
    comp_path = os.path.join(ARTIFACTS_DIR, "model_comparison.csv")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df_combined.to_csv(comp_path, index=False)
    print(f"💾 Saved model comparison CSV → {comp_path}")

    # --- Plot comparison ---
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]

    # Melt data for plotting
    df_melt = df_combined.melt(id_vars=["Model"], value_vars=metrics,
                               var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(8, 5))

    # Create grouped bar chart
    for metric in metrics:
        subset = df_melt[df_melt["Metric"] == metric]
        ax.bar(subset["Model"], subset["Score"], label=metric, alpha=0.7)

    plt.title("Model Performance Comparison", fontsize=14, fontweight="bold")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    save_plot(fig, "model_comparison.png")
    plt.show()

    print("✅ Model comparison complete!")

if __name__ == "__main__":
    main()
