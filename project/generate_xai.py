"""Script para gerar XAI da imagem de teste"""
import sys
import os
sys.path.append(os.getcwd())

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier
import json
from datetime import datetime

plt.style.use('default')

# Configuração
features_path = 'datasets/features_teste/multimodal_features.csv'
model_path = 'models/model.pkl'
output_dir = 'artifacts/xai_reports'
image_name = '001.jpg'

os.makedirs(output_dir, exist_ok=True)

# Carrega e processa dados
df = pd.read_csv(features_path)
feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
X = df[feature_cols]

classifier = SimpleHybridTEAClassifier()
classifier.load(model_path)

prob_positive = classifier.predict(X)[0]
prob_negative = 1 - prob_positive
prediction = 'AUTISTIC' if prob_positive > 0.5 else 'NON-AUTISTIC'
confidence = max(prob_positive, prob_negative)

print(f'🎯 Gerando relatório XAI completo para {image_name}')
print(f'📊 Predição: {prediction} ({confidence:.3f} confiança)')

# Análise de features
rf_model = classifier.rf_model
feature_importance = rf_model.feature_importances_

top_n = 15
top_indices = np.argsort(feature_importance)[-top_n:]
top_features = [feature_cols[i] for i in top_indices]
top_importance = feature_importance[top_indices]
top_values = X.iloc[0, top_indices].values

# Criar visualização
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(f'Análise XAI - {image_name} | Predição: {prediction} ({confidence:.2f})', fontsize=16, fontweight='bold')

# 1. Feature Importance
ax1 = axes[0, 0]
colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(top_importance)))
bars = ax1.barh(range(len(top_features)), top_importance, color=colors)
ax1.set_yticks(range(len(top_features)))
ax1.set_yticklabels([f.replace('fused_feature_', 'F') for f in top_features], fontsize=8)
ax1.set_xlabel('Importância da Feature')
ax1.set_title('Top 15 Features Mais Importantes')
ax1.grid(True, alpha=0.3)

# 2. Feature Values
ax2 = axes[0, 1]
colors_val = ['red' if val > 0 else 'blue' if val < 0 else 'gray' for val in top_values]
ax2.barh(range(len(top_features)), top_values, color=colors_val, alpha=0.7)
ax2.set_yticks(range(len(top_features)))
ax2.set_yticklabels([f.replace('fused_feature_', 'F') for f in top_features], fontsize=8)
ax2.set_xlabel('Valor da Feature')
ax2.set_title('Valores das Features Principais')
ax2.grid(True, alpha=0.3)
ax2.axvline(x=0, color='black', linestyle='--', alpha=0.5)

# 3. Distribuição de Probabilidades
ax3 = axes[1, 0]
probs = [prob_negative * 100, prob_positive * 100]
labels = ['NON-AUTISTIC', 'AUTISTIC']
colors_pie = ['lightblue', 'lightcoral']
wedges, texts, autotexts = ax3.pie(probs, labels=labels, colors=colors_pie, 
                                   autopct='%1.1f%%', startangle=90)
ax3.set_title('Distribuição de Probabilidades')

# 4. Análise por Modalidade
ax4 = axes[1, 1]
n_aus = 17
n_microexps = 8  
n_embeddings = 1024

au_end = n_aus
microexp_end = au_end + n_microexps
embedding_end = microexp_end + n_embeddings

modality_importance = {
    'AUs': np.mean(feature_importance[:au_end]),
    'MicroExp': np.mean(feature_importance[au_end:microexp_end]), 
    'Embeddings': np.mean(feature_importance[microexp_end:embedding_end]),
    'Fuzzy': np.mean(feature_importance[embedding_end:])
}

modalities = list(modality_importance.keys())
importances = list(modality_importance.values())
colors_mod = ['gold', 'lightgreen', 'lightblue', 'lightpink']

bars3 = ax4.bar(modalities, importances, color=colors_mod, alpha=0.8)
ax4.set_ylabel('Score de Importância')
ax4.set_title('Importância por Modalidade')
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()

# Salva visualização
plot_path = os.path.join(output_dir, 'xai_analysis_001.png')
plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# Gera relatório textual
report_path = os.path.join(output_dir, 'xai_report_001.txt')

with open(report_path, 'w', encoding='utf-8') as f:
    f.write('=' * 80 + '\n')
    f.write('RELATÓRIO DE EXPLICABILIDADE (XAI) - TEA BIOMARKER\n')
    f.write('=' * 80 + '\n\n')
    
    f.write(f'📸 Imagem: {image_name}\n')
    f.write(f'🕒 Data: {datetime.now().strftime("%d/%m/%Y %H:%M:%S")}\n')
    f.write(f'🤖 Modelo: SimpleHybridTEAClassifier\n')
    f.write(f'📊 Features: {len(feature_cols)} dimensões\n\n')
    
    f.write('📊 RESULTADO:\n')
    f.write('-' * 40 + '\n')
    f.write(f'🎯 Predição: {prediction}\n')
    f.write(f'📈 Confiança: {confidence:.3f} ({confidence*100:.1f}%)\n')
    f.write(f'🔴 P(Autistic): {prob_positive:.4f}\n')
    f.write(f'🔵 P(Non-Autistic): {prob_negative:.4f}\n\n')
    
    f.write('🔍 MODALIDADES:\n')
    f.write('-' * 40 + '\n')
    for mod, imp in modality_importance.items():
        f.write(f'{mod:12}: {imp:.6f}\n')
    f.write('\n')
    
    f.write(f'⭐ TOP {top_n} FEATURES:\n')
    f.write('-' * 40 + '\n')
    for i, (feature, imp, val) in enumerate(zip(
        reversed(top_features), reversed(top_importance), reversed(top_values)
    ), 1):
        f.write(f'{i:2}. {feature:20} | {imp:.6f} | {val:+.3f}\n')

print(f'✅ XAI gerado:')
print(f'   📊 Gráfico: {plot_path}')
print(f'   📝 Relatório: {report_path}')
print(f'\n🎉 ANÁLISE CONCLUÍDA!')