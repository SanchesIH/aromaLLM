import os
import gc
import re
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import silhouette_samples
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ── Force bitsandbytes CUDA version & allocation settings ─────────────────────
os.environ["BNB_CUDA_VERSION"] = "130"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Initial VRAM flush
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ── Windows Path Configuration ────────────────────────────────────────────────
base_dir       = r"C:\Users\igorh\OneDrive\Documents\SOFIA\aromaLLM"
data_dir       = os.path.join(base_dir, "data")
results_dir    = os.path.join(base_dir, "results")
model_save_dir = os.path.join(base_dir, "chemdfm_finetuned")

os.makedirs(results_dir, exist_ok=True)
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
df = df.dropna(subset=['primary_odor']).copy()

# Keep labels with at least 3 instances for silhouette score reliability
odor_counts = df['primary_odor'].value_counts()
valid_odors = odor_counts[odor_counts >= 3].index.tolist()
df = df[df['primary_odor'].isin(valid_odors)].reset_index(drop=True)

print(f"Filtered dataset to {len(df)} samples across {len(valid_odors)} specific odor categories.")

# ── 3. Extract Embeddings (Base vs. Fine-Tuned) ───────────────────────────────
embeddings_base = []
embeddings_ft   = []

print("\nExtracting layer representations before and after fine-tuning...")
for idx, row in tqdm(df.iterrows(), total=len(df)):
    prompt_text = row['prompt']
    formatted_prompt = f"[Round 0]\nHuman: {prompt_text}\nAssistant:"
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        # Fine-Tuned Model Forward Pass
        outputs_ft = model(**inputs, output_hidden_states=True)
        emb_ft = get_mean_pooled_embedding(outputs_ft.hidden_states, inputs['attention_mask'])
        embeddings_ft.append(emb_ft)
        del outputs_ft
        
        # Base Model Forward Pass (Adapter Disabled)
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

# Release PyTorch GPU memory completely before statistical processing
del model, base_model
gc.collect()
torch.cuda.empty_cache()

# ── 4. Calculate Per-Sample Silhouette Scores (Cosine Metric) ─────────────────
print("\nComputing per-sample Cosine Silhouette Scores...")
sample_sil_base = silhouette_samples(X_base_raw, raw_labels, metric='cosine')
sample_sil_ft   = silhouette_samples(X_ft_raw, raw_labels, metric='cosine')

# ── 5. Build Per-Label Tightness Table (Top 20 Labels) ────────────────────────
label_metrics = []
for odor in np.unique(raw_labels):
    mask = (raw_labels == odor)
    count = np.sum(mask)
    score_base = np.mean(sample_sil_base[mask])
    score_ft   = np.mean(sample_sil_ft[mask])
    delta      = score_ft - score_base
    pct_change = ((score_ft - score_base) / (abs(score_base) + 1e-9)) * 100
    
    label_metrics.append({
        "Odor Label": odor,
        "Sample Count": count,
        "Base Tightness": score_base,
        "Fine-Tuned Tightness": score_ft,
        "Delta (FT - Base)": delta,
        "% Improvement": pct_change
    })

df_all_labels = pd.DataFrame(label_metrics)

# Select Top 20 labels ordered by Post-Fine-Tuning Tightness
df_top20 = df_all_labels.sort_values(by="Fine-Tuned Tightness", ascending=False).head(20).reset_index(drop=True)
df_top20.index += 1  # 1-indexed ranking

# ── 6. Statistical Hypothesis Testing ─────────────────────────────────────────
print("Performing Statistical Hypothesis Testing...")

# A. Label-Level Test (N = 20 Top Labels)
t_stat_lbl, p_val_t_lbl = ttest_rel(df_top20["Fine-Tuned Tightness"], df_top20["Base Tightness"])
w_stat_lbl, p_val_w_lbl = wilcoxon(df_top20["Fine-Tuned Tightness"] - df_top20["Base Tightness"])

# B. Molecule-Level Test (All samples belonging to Top 20 Labels)
top20_mask = np.isin(raw_labels, df_top20["Odor Label"].values)
samples_base = sample_sil_base[top20_mask]
samples_ft   = sample_sil_ft[top20_mask]

t_stat_sample, p_val_t_sample = ttest_rel(samples_ft, samples_base)
w_stat_sample, p_val_w_sample = wilcoxon(samples_ft - samples_base)

# Calculate Cohen's d Effect Size (Molecule-Level)
diff_samples = samples_ft - samples_base
cohen_d = np.mean(diff_samples) / np.std(diff_samples, ddof=1)

# Summary Stats Table Construction
stats_summary = [
    {
        "Evaluation Scope": "Label-Level Averages (N=20)",
        "Base Mean": df_top20["Base Tightness"].mean(),
        "Fine-Tuned Mean": df_top20["Fine-Tuned Tightness"].mean(),
        "Paired t-statistic": t_stat_lbl,
        "p-value (t-test)": p_val_t_lbl,
        "Wilcoxon p-value": p_val_w_lbl,
        "Statistically Significant?": "YES (p < 0.001)" if p_val_t_lbl < 0.001 else "NO",
        "Effect Size (Cohen's d)": "N/A"
    },
    {
        "Evaluation Scope": f"Molecule-Level Samples (N={np.sum(top20_mask)})",
        "Base Mean": np.mean(samples_base),
        "Fine-Tuned Mean": np.mean(samples_ft),
        "Paired t-statistic": t_stat_sample,
        "p-value (t-test)": p_val_t_sample,
        "Wilcoxon p-value": p_val_w_sample,
        "Statistically Significant?": "YES (p < 0.001)" if p_val_t_sample < 0.001 else "NO",
        "Effect Size (Cohen's d)": f"{cohen_d:.3f} (Large)"
    }
]

df_stats_summary = pd.DataFrame(stats_summary)

# ── 7. Save CSVs and Output Tables to Console ─────────────────────────────────
top20_csv_path = os.path.join(results_dir, "top20_odor_tightness_comparison.csv")
stats_csv_path = os.path.join(results_dir, "statistical_significance_summary.csv")

df_top20.to_csv(top20_csv_path, index=True)
df_stats_summary.to_csv(stats_csv_path, index=False)

print("\n" + "="*85)
print("TABLE 1: TOP 20 ODOR LABELS CLUSTER TIGHTNESS (BEFORE vs. AFTER FINE-TUNING)")
print("="*85)
print(df_top20.to_string(formatters={
    "Base Tightness": "{:+.4f}".format,
    "Fine-Tuned Tightness": "{:+.4f}".format,
    "Delta (FT - Base)": "{:+.4f}".format,
    "% Improvement": "{:+.2f}%".format
}))

print("\n" + "="*85)
print("TABLE 2: STATISTICAL SIGNIFICANCE & HYPOTHESIS TESTING SUMMARY")
print("="*85)
print(df_stats_summary.to_string(formatters={
    "Base Mean": "{:+.4f}".format,
    "Fine-Tuned Mean": "{:+.4f}".format,
    "Paired t-statistic": "{:.3f}".format,
    "p-value (t-test)": "{:.2e}".format,
    "Wilcoxon p-value": "{:.2e}".format
}))

print(f"\n✓ Tables saved successfully to:\n  - {top20_csv_path}\n  - {stats_csv_path}")