import pandas as pd
import matplotlib.pyplot as plt
import os

# --- Paths to performance summaries ---
models = {
    "TD3+SAC": "/content/Model1/performance_summary_td3_sac_test.csv",
    "SAC+PPO": "/content/Model2/performance_summary_sac_ppo_test.csv",
    "DDPG+TD3": "/content/Model3/performance_summary_ddpg_td3_test.csv",
    "Dynamic Selector": "/content/DynamicModel/performance_test.csv"
}

# --- Load all test performance files into one DataFrame ---
combined = []
for model_name, path in models.items():
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["Model"] = model_name
        combined.append(df)
    else:
        print(f"⚠️ Missing file: {path}")

if not combined:
    raise FileNotFoundError("None of the model performance files were found.")

df_all = pd.concat(combined, ignore_index=True)

# --- Select only metric columns (exclude identifiers) ---
excluded_cols = ["Epoch", "Level", "Phase", "Model"]
metric_cols = [col for col in df_all.columns if col not in excluded_cols]

# --- Plot bar chart for each metric ---
output_folder = "/content/plots"
os.makedirs(output_folder, exist_ok=True)

for metric in metric_cols:
    plt.figure(figsize=(10, 6))
    pivot_df = df_all.pivot_table(index="Level", columns="Model", values=metric)
    pivot_df.plot(kind="bar", figsize=(10, 6))
    plt.title(f"{metric} Comparison Across Models")
    plt.ylabel(metric)
    plt.xlabel("Task Load Level")
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    plt.tight_layout()
    
    plot_path = os.path.join(output_folder, f"{metric.replace(' ', '_')}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"✅ Saved: {plot_path}")
