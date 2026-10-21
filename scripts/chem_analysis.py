import os
import gc

# ── Force bitsandbytes CUDA version & allocation settings ─────────────────────
os.environ["BNB_CUDA_VERSION"] = "130"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from peft import PeftModel
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import umap

# Initial VRAM flush
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ── Windows Path Configuration ────────────────────────────────────────────────
base_dir       = r"C:\Users\igorh\OneDrive\Documents\SOFIA\aromaLLM"
data_dir       = os.path.join(base_dir, "data")
fig_dir        = os.path.join(base_dir, "figs")
model_save_dir = os.path.join(base_dir, "chemdfm_finetuned")

os.makedirs(fig_dir, exist_ok=True)
test_csv_path  = os.path.join(data_dir, "test.csv")

# ── Helper Functions ──────────────────────────────────────────────────────────
def extract_primary_odor(text):
    if not isinstance(text, str):
        return None
    match = re.search(r"primary odors.*?are:\s*([^,.]+)", text, re.IGNORECASE)
    if match:
        odor = match.group(1).strip().lower()
        if odor not in ["other", "unknown", "none", ""]:
            return odor
    return None

def get_mean_pooled_embedding(hidden_states, attention_mask):
    last_hidden = hidden_states[-1]
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    mean_pooled = sum_embeddings / sum_mask
    return mean_pooled.squeeze(0).cpu().to(torch.float32).numpy()

# ── 1. Load Tokenizer & Model ─────────────────────────────────────────────────
print("Loading Tokenizer and Model with 4-bit bfloat16 setup...")
tokenizer = AutoTokenizer.from_pretrained(model_save_dir, trust_remote_code=True)
tokenizer.padding_side = "left"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

base_model_id = "OpenDFM/ChemDFM-v1.5-8B"
max_memory = {0: "6.0GiB", "cpu": "24GiB"}

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory=max_memory,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
)

model = PeftModel.from_pretrained(base_model, model_save_dir)
model.eval()

# ── 2. Load Dataset & Filter Specific Labels Only ─────────────────────────────
print(f"Loading evaluation data from {test_csv_path}...")
df = pd.read_csv(test_csv_path)

df['primary_odor'] = df['completion'].apply(extract_primary_odor)

# Drop any row without a specific odor label
df = df.dropna(subset=['primary_odor']).copy()

# Keep only labels that have at least 5 instances for reliable clustering
odor_counts = df['primary_odor'].value_counts()
valid_odors = odor_counts[odor_counts >= 5].index.tolist()
df = df[df['primary_odor'].isin(valid_odors)].reset_index(drop=True)

print(f"Filtered dataset to {len(df)} samples across {len(valid_odors)} specific odor categories.")

# ── 3. Extract Embeddings ─────────────────────────────────────────────────────
embeddings_base = []
embeddings_ft   = []

print("\nExtracting layer representations before and after fine-tuning...")
for idx, row in tqdm(df.iterrows(), total=len(df)):
    prompt_text = row['prompt']
    formatted_prompt = f"[Round 0]\nHuman: {prompt_text}\nAssistant:"
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs_ft = model(**inputs, output_hidden_states=True)
        emb_ft = get_mean_pooled_embedding(outputs_ft.hidden_states, inputs['attention_mask'])
        embeddings_ft.append(emb_ft)
        del outputs_ft
        
        with model.disable_adapter():
            outputs_base = model(**inputs, output_hidden_states=True)
            emb_base = get_mean_pooled_embedding(outputs_base.hidden_states, inputs['attention_mask'])
            embeddings_base.append(emb_base)
            del outputs_base

    del inputs
    if idx % 20 == 0:
        torch.cuda.empty_cache()

X_base_raw = np.array(embeddings_base)
X_ft_raw   = np.array(embeddings_ft)
raw_labels  = df['primary_odor'].values

# Free PyTorch model memory
del model, base_model
gc.collect()
torch.cuda.empty_cache()

# ── 4. Pre-Analysis: Calculate Cluster Tightness per Label ───────────────────
print("\nPerforming Cluster Tightness Pre-Analysis on Fine-Tuned Space...")

# Compute per-sample Silhouette Scores using Cosine distance on FT embeddings
sample_silhouette_scores = silhouette_samples(X_ft_raw, raw_labels, metric='cosine')

label_tightness = {}
for odor in np.unique(raw_labels):
    mask = (raw_labels == odor)
    label_tightness[odor] = np.mean(sample_silhouette_scores[mask])

# Sort odors by tightness score (descending)
sorted_tightness = sorted(label_tightness.items(), key=lambda item: item[1], reverse=True)

print("\n--- Cluster Tightness Ranking (Fine-Tuned Space) ---")
for rank, (odor, score) in enumerate(sorted_tightness, 1):
    count = np.sum(raw_labels == odor)
    print(f"  {rank:2d}. Odor: '{odor:<14}' | Tightness Score: {score:+.4f} | Samples: {count}")

# Select Top 10 tightest-clustering odor labels
TOP_N_CLUSTERS = 10
selected_top_odors = [item[0] for item in sorted_tightness[:TOP_N_CLUSTERS]]

print(f"\nSelecting Top {TOP_N_CLUSTERS} tightest clusters for visualization:\n{selected_top_odors}")

# Filter matrices to retain ONLY the top 10 clustering labels
filter_mask = np.isin(raw_labels, selected_top_odors)

X_base = X_base_raw[filter_mask]
X_ft   = X_ft_raw[filter_mask]
labels = raw_labels[filter_mask]

# ── 5. Dimensionality Reduction ──────────────────────────────────────────────
print("\nRunning Dimensionality Reduction on Selected Top 10 Clusters...")

pca_base = PCA(n_components=2, random_state=42).fit_transform(X_base)
pca_ft   = PCA(n_components=2, random_state=42).fit_transform(X_ft)

tsne = TSNE(n_components=2, perplexity=min(30, len(X_base)-1), random_state=42, init='pca', learning_rate='auto')
tsne_base = tsne.fit_transform(X_base)
tsne_ft   = tsne.fit_transform(X_ft)

reducer = umap.UMAP(n_neighbors=min(15, len(X_base)-1), min_dist=0.1, n_components=2, random_state=42)
umap_base = reducer.fit_transform(X_base)
umap_ft   = reducer.fit_transform(X_ft)

# ── 6. Visualization Dashboard ───────────────────────────────────────────────
print("\nPlotting Comparative Dashboard...")
unique_labels = sorted(list(set(labels)))
palette = sns.color_palette("tab10", n_colors=len(unique_labels))
color_dict = dict(zip(unique_labels, palette))

fig, axes = plt.subplots(3, 2, figsize=(16, 20))
plt.suptitle(
    f"Representation Space Evolution (Top {TOP_N_CLUSTERS} Tightest Odor Clusters)\nBase vs. Fine-Tuned ChemDFM",
    fontsize=18, fontweight='bold', y=0.98
)

reduction_methods = [
    ("PCA Projection", pca_base, pca_ft),
    ("t-SNE Manifold", tsne_base, tsne_ft),
    ("UMAP Embedding", umap_base, umap_ft)
]

for row_idx, (method_name, data_base, data_ft) in enumerate(reduction_methods):
    # Base Model (Left Column)
    ax_left = axes[row_idx, 0]
    sns.scatterplot(
        x=data_base[:, 0], y=data_base[:, 1], hue=labels, palette=color_dict,
        ax=ax_left, s=65, alpha=0.85, edgecolor='k', linewidth=0.3
    )
    ax_left.set_title(f"{method_name} — Base ChemDFM (Unstructured)", fontsize=12, fontweight='bold')
    ax_left.grid(True, linestyle='--', alpha=0.4)
    ax_left.get_legend().remove()
    
    # Fine-Tuned Model (Right Column)
    ax_right = axes[row_idx, 1]
    sns.scatterplot(
        x=data_ft[:, 0], y=data_ft[:, 1], hue=labels, palette=color_dict,
        ax=ax_right, s=65, alpha=0.85, edgecolor='k', linewidth=0.3
    )
    ax_right.set_title(f"{method_name} — Fine-Tuned ChemDFM (Tight Clusters)", fontsize=12, fontweight='bold')
    ax_right.grid(True, linestyle='--', alpha=0.4)
    ax_right.get_legend().remove()

handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles, legend_labels, loc='lower center', bbox_to_anchor=(0.5, 0.01),
    ncol=5, title="Top 10 Specific Odor Labels", title_fontsize='12', fontsize='11'
)

plt.tight_layout(rect=[0, 0.05, 1, 0.96])

output_plot_path = os.path.join(fig_dir, "top10_tightest_odor_clusters_comparison.png")
plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
print(f"✓ Visualization comparison successfully saved to:\n  {output_plot_path}")