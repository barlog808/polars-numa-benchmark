import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

if len(sys.argv) < 2:
    print("Usage: python3 3_plot_results.py <file.csv>")
    sys.exit(1)

csv_file = sys.argv[1]
df = pd.read_csv(csv_file)

df = df.dropna(subset=['Operation'])
df['Operation'] = df['Operation'].astype(str)

machine = df['Machine'].iloc[0]
mode = df['Mode'].iloc[0]
filename_png = csv_file.replace('.csv', '.png')

# Titre mis à jour en Level 2
plot_title = (
    f"Level 2: Isolated NUMA Performance (Compute Only) | Engine: Polars\n"
    f"Machine: {machine} | Mode: {mode.upper()} | Operations: {', '.join(df['Operation'].unique())}\n"
    f"Sweep: from {df['Size_MB'].min()} MB to {df['Size_MB'].max()} MB"
)

fig = plt.figure(figsize=(22, 14))
fig.suptitle(plot_title, fontsize=18, fontweight='bold', y=0.98)
gs = fig.add_gridspec(6, 2, hspace=0.6, wspace=0.15)

ax_time = fig.add_subplot(gs[0:3, 0])
ax_misses = fig.add_subplot(gs[3:6, 0])
ax_ipc = fig.add_subplot(gs[0:2, 1])
ax_refs = fig.add_subplot(gs[2:4, 1])
ax_branches = fig.add_subplot(gs[4:6, 1])

axes = {
    "Execution_Time_Sec": (ax_time, "Execution Time (Noise Removed)", "Seconds (s)"),
    "LLC_Misses": (ax_misses, "L3 Cache Misses (LLC Misses)", "Count"),
    "IPC": (ax_ipc, "Instructions Per Cycle (IPC)", "Instructions / Cycle"),
    "LLC_Refs": (ax_refs, "L3 Cache References (LLC Refs)", "Count"),
    "Branch_Misses": (ax_branches, "Branch Prediction Misses", "Count")
}

colors = {'JOIN': 'red', 'GROUPBY': 'blue'}
markers = {'JOIN': 'o', 'GROUPBY': 's'}

for metric, (ax, title, ylabel) in axes.items():
    
    # Seaborn lineplot : calcule la moyenne et affiche les barres d'erreur (sd = standard deviation)
    sns.lineplot(
        data=df,
        x="Size_MB",
        y=metric,
        hue="Operation",
        style="Operation",
        markers=markers,
        dashes=False,
        palette=colors,
        errorbar="sd",  # Affiche l'écart-type (Standard Deviation)
        err_style="bars", # Style barre verticale au lieu d'une zone ombrée
        err_kws={'capsize': 5, 'elinewidth': 2}, # Ajoute les petites barres horizontales au bout (cap)
        linewidth=2,
        ax=ax
    )
    
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel(ylabel)
    ax.set_xlabel("DataFrame Memory Size (MB)", fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    # Nettoyage pour ne pas répéter la légende 5 fois
    if metric != "Execution_Time_Sec":
        ax.get_legend().remove()

plt.savefig(filename_png, dpi=300, bbox_inches='tight')
print(f"📊 Dashboard exported to: {filename_png}")
