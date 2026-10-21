import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ── Configurações de Caminho ──────────────────────────────────────────────
# Altere para o caminho onde seu arquivo está salvo localmente
csv_path = r"C:\Users\igorh\OneDrive\Documents\SOFIA\aromaLLM\metrics\test_generation_results_detailed.csv"
fig_dir = "/home/claude/figs"
os.makedirs(fig_dir, exist_ok=True)

# ── Extração e Processamento das Labels ──────────────────────────────────
def extract_primary_odors(text):
    if not isinstance(text, str):
        return set()
    # Captura tudo entre "primary odors present in this molecule are:" e o próximo ponto final
    match = re.search(r"primary odors present in this molecule are:\s*([^.]+)\.", text, re.IGNORECASE)
    if match:
        # Limpa espaços e padroniza para minúsculas/capitalizado para evitar duplicatas (ex: 'fruity' vs 'Fruity')
        odors = [o.strip().capitalize() for o in match.group(1).split(',')]
        return set(odors)
    return set()

print("Carregando e processando o arquivo de resultados...")
df = pd.read_csv(csv_path)

# Dicionários para rastrear Verdadeiros Positivos (TP), Falsos Positivos (FP) e Falsos Negativos (FN)
all_labels = set()
tp_count = Counter()
fp_count = Counter()
fn_count = Counter()
occurrence_count = Counter()

for _, row in df.iterrows():
    true_set = extract_primary_odors(row['true_completion'])
    pred_set = extract_primary_odors(row['generated_text'])
    
    # Atualiza contagem global de ocorrências reais
    for label in true_set:
        occurrence_count[label] += 1
        all_labels.add(label)
    for label in pred_set:
        all_labels.add(label)
        
    # Calcula métricas por label nesta linha
    for label in true_set:
        if label in pred_set:
            tp_count[label] += 1
        else:
            fn_count[label] += 1
            
    for label in pred_set:
        if label not in true_set:
            fp_count[label] += 1

# ── Cálculo do F1-Score por Categoria ─────────────────────────────────────
metrics_data = []
# Filtro mínimo de ocorrências para não enviesar com labels que apareceram apenas 1 vez
MIN_OCCURRENCES = 3 

for label in all_labels:
    tp = tp_count[label]
    fp = fp_count[label]
    fn = fn_count[label]
    total_real = occurrence_count[label]
    
    if total_real < MIN_OCCURRENCES:
        continue
        
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    metrics_data.append({
        "Odor": label,
        "F1-Score": f1,
        "Ocorrências": total_real
    })

metrics_df = pd.DataFrame(metrics_data).sort_values(by="F1-Score", ascending=False)

# Separa o Top 7 melhores e Top 7 piores
top_best = metrics_df.head(7)
top_worst = metrics_df.tail(7).sort_values(by="F1-Score", ascending=True)

# ── Plotagem dos Resultados ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)

# Gráfico da Esquerda: Melhores Predições
sns.barplot(
    data=top_best, 
    x="F1-Score", 
    y="Odor", 
    ax=axes[0], 
    palette="crest",
    hue="Odor",
    legend=False
)
axes[0].set_title("Top 7 Odores Melhor Preditos (Maior F1-Score)", fontsize=12, pad=10)
axes[0].set_xlabel("F1-Score")
axes[0].set_ylabel("Categoria de Odor")

# Adiciona os valores de n= nas barras
for i, row in enumerate(top_best.itertuples()):
    axes[0].text(row._2 + 0.01, i, f"n={row.Ocorrências}", va='center', fontsize=9, color='gray')

# Gráfico da Direita: Piores Predições
sns.barplot(
    data=top_worst, 
    x="F1-Score", 
    y="Odor", 
    ax=axes[1], 
    palette="flare",
    hue="Odor",
    legend=False
)
axes[1].set_title("Top 7 Odores Pior Preditos (Menor F1-Score)", fontsize=12, pad=10)
axes[1].set_xlabel("F1-Score")
axes[1].set_ylabel("")

for i, row in enumerate(top_worst.itertuples()):
    axes[1].text(row._2 + 0.01, i, f"n={row.Ocorrências}", va='center', fontsize=9, color='gray')

plt.suptitle("Análise de Performance do Modelo por Categoria Olfativa", fontsize=14, weight='bold', y=1.02)
sns.despine()
plt.tight_layout()

# Salva a figura
save_path = os.path.join(fig_dir, "odor_performance_metrics.png")
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"\nGráfico salvo com sucesso em: {save_path}")
plt.close()

# Exibe resumo no terminal
print("\n=== RESUMO DE PERFORMANCE ===")
print("\nMELHORES:")
print(top_best.to_string(index=False))
print("\nPIORES:")
print(top_worst.to_string(index=False))