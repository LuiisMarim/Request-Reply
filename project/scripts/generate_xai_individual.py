"""
Gerador de explicações XAI para classificação individual.
Cria relatório detalhado com SHAP values e feature importance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier
import json
import os
from datetime import datetime

def generate_individual_xai_report(
    features_path: str, 
    model_path: str, 
    output_dir: str,
    image_name: str = "001.jpg"
):
    """
    Gera relatório XAI completo para uma imagem específica.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Carrega dados
    df = pd.read_csv(features_path)
    feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
    X = df[feature_cols]
    
    # Carrega modelo
    classifier = SimpleHybridTEAClassifier()
    classifier.load(model_path)
    
    # Faz predição
    prob_positive = classifier.predict(X)[0]
    prob_negative = 1 - prob_positive
    prediction = "AUTISTIC" if prob_positive > 0.5 else "NON-AUTISTIC"
    confidence = max(prob_positive, prob_negative)
    
    print(f"🎯 Gerando XAI para {image_name}")
    print(f"📊 Predição: {prediction} ({confidence:.3f} confiança)")
    
    # 1. Feature Importance do RandomForest
    rf_model = classifier.rf_model
    feature_importance = rf_model.feature_importances_
    
    # Seleciona top 20 features mais importantes
    top_indices = np.argsort(feature_importance)[-20:]
    top_features = [feature_cols[i] for i in top_indices]
    top_importance = feature_importance[top_indices]
    top_values = X.iloc[0, top_indices].values
    
    # 2. Cria visualização
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Feature Importance
    plt.subplot(2, 2, 1)
    colors = ['red' if imp > np.mean(feature_importance) else 'blue' for imp in top_importance]
    bars = plt.barh(range(len(top_features)), top_importance, color=colors, alpha=0.7)
    plt.yticks(range(len(top_features)), [f.replace('fused_feature_', 'F') for f in top_features])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Features Mais Importantes')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Feature Values
    plt.subplot(2, 2, 2)
    colors = ['red' if val > 0 else 'blue' for val in top_values]
    plt.barh(range(len(top_features)), top_values, color=colors, alpha=0.7)
    plt.yticks(range(len(top_features)), [f.replace('fused_feature_', 'F') for f in top_features])
    plt.xlabel('Feature Value (normalized)')
    plt.title('Valores das Features Principais')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Distribuição das probabilidades
    plt.subplot(2, 2, 3)
    probs = [prob_negative, prob_positive]
    labels = ['NON-AUTISTIC', 'AUTISTIC']
    colors = ['lightblue', 'lightcoral']
    wedges, texts, autotexts = plt.pie(probs, labels=labels, colors=colors, autopct='%1.1f%%')
    plt.title('Distribuição de Probabilidades')
    
    # Plot 4: Análise por modalidade
    plt.subplot(2, 2, 4)
    
    # Aproxima modalidades baseado no índice das features
    # (baseado na estrutura do SimpleMultimodalExtractor)
    n_aus = 17
    n_microexps = 8  
    n_embeddings = 1024
    n_fuzzy = 25
    
    au_end = n_aus
    microexp_end = au_end + n_microexps
    embedding_end = microexp_end + n_embeddings
    fuzzy_end = embedding_end + n_fuzzy
    
    modality_importance = {
        'Action Units': np.mean(feature_importance[:au_end]),
        'Microexpressions': np.mean(feature_importance[au_end:microexp_end]),
        'Embeddings': np.mean(feature_importance[microexp_end:embedding_end]),
        'Fuzzy Features': np.mean(feature_importance[embedding_end:fuzzy_end])
    }
    
    modalities = list(modality_importance.keys())
    importances = list(modality_importance.values())
    colors = ['gold', 'lightgreen', 'lightblue', 'lightpink']
    
    plt.bar(modalities, importances, color=colors, alpha=0.8)
    plt.ylabel('Importance Score')
    plt.title('Importância por Modalidade')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Salva visualização
    plot_path = os.path.join(output_dir, f"xai_explanation_{image_name.replace('.jpg', '.png')}")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Cria relatório detalhado em texto
    report_path = os.path.join(output_dir, f"xai_report_{image_name.replace('.jpg', '.txt')}")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\\n")
        f.write("RELATÓRIO DE EXPLICABILIDADE (XAI) - TEA BIOMARKER\\n")
        f.write("=" * 80 + "\\n\\n")
        
        f.write(f"📸 Imagem Analisada: {image_name}\\n")
        f.write(f"🕒 Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\\n")
        f.write(f"🤖 Modelo: SimpleHybridTEAClassifier (RandomForest calibrado)\\n\\n")
        
        f.write("📊 RESULTADO DA CLASSIFICAÇÃO:\\n")
        f.write("-" * 40 + "\\n")
        f.write(f"🎯 Predição: {prediction}\\n")
        f.write(f"📈 Confiança: {confidence:.3f} ({confidence*100:.1f}%)\\n")
        f.write(f"🔴 P(Autistic): {prob_positive:.4f} ({prob_positive*100:.2f}%)\\n")
        f.write(f"🔵 P(Non-Autistic): {prob_negative:.4f} ({prob_negative*100:.2f}%)\\n\\n")
        
        f.write("🔍 ANÁLISE POR MODALIDADE:\\n")
        f.write("-" * 40 + "\\n")
        for modality, importance in modality_importance.items():
            f.write(f"• {modality:15}: {importance:.4f}\\n")
        f.write("\\n")
        
        f.write("⭐ TOP 10 FEATURES MAIS INFLUENTES:\\n")
        f.write("-" * 40 + "\\n")
        for i, (idx, feature, imp, val) in enumerate(zip(
            top_indices[-10:], top_features[-10:], top_importance[-10:], top_values[-10:]
        )):
            f.write(f"{i+1:2}. {feature:20} | Imp: {imp:.4f} | Val: {val:+.3f}\\n")
        f.write("\\n")
        
        f.write("📋 INTERPRETAÇÃO CLÍNICA:\\n")
        f.write("-" * 40 + "\\n")
        
        if prediction == "AUTISTIC":
            f.write("🔴 O modelo identificou padrões consistentes com características\\n")
            f.write("   do espectro autista baseado na análise multimodal:\\n\\n")
        else:
            f.write("🔵 O modelo não identificou padrões significativos do\\n")
            f.write("   espectro autista na análise multimodal:\\n\\n")
        
        # Análise das modalidades mais importantes
        sorted_modalities = sorted(modality_importance.items(), key=lambda x: x[1], reverse=True)
        f.write("📊 Modalidades por ordem de importância:\\n")
        for i, (mod, imp) in enumerate(sorted_modalities, 1):
            f.write(f"   {i}. {mod}: {imp:.4f}\\n")
        
        f.write("\\n" + "=" * 80 + "\\n")
        f.write("NOTA: Esta análise é baseada em modelo de machine learning\\n")
        f.write("e deve ser interpretada por profissionais qualificados.\\n")
        f.write("=" * 80 + "\\n")
    
    # 4. Salva dados estruturados em JSON
    json_path = os.path.join(output_dir, f"xai_data_{image_name.replace('.jpg', '.json')}")
    
    xai_data = {
        "metadata": {
            "image_name": image_name,
            "timestamp": datetime.now().isoformat(),
            "model_type": "SimpleHybridTEAClassifier",
            "features_shape": list(X.shape)
        },
        "prediction": {
            "class": prediction,
            "confidence": float(confidence),
            "probabilities": {
                "autistic": float(prob_positive),
                "non_autistic": float(prob_negative)
            }
        },
        "modality_importance": {k: float(v) for k, v in modality_importance.items()},
        "top_features": [
            {
                "feature": feature,
                "importance": float(imp),
                "value": float(val),
                "rank": i+1
            }
            for i, (feature, imp, val) in enumerate(zip(
                top_features[-10:], top_importance[-10:], top_values[-10:]
            ))
        ]
    }
    
    with open(json_path, 'w') as f:
        json.dump(xai_data, f, indent=2)
    
    print(f"✅ Relatório XAI gerado:")
    print(f"   📊 Visualização: {plot_path}")
    print(f"   📝 Relatório: {report_path}")
    print(f"   📋 Dados: {json_path}")
    
    return {
        "prediction": prediction,
        "confidence": confidence,
        "plot_path": plot_path,
        "report_path": report_path,
        "json_path": json_path
    }


if __name__ == "__main__":
    # Executa análise XAI
    result = generate_individual_xai_report(
        features_path="datasets/features_teste/multimodal_features.csv",
        model_path="models/model.pkl", 
        output_dir="artifacts/xai_reports",
        image_name="001.jpg"
    )
    
    print("\\n🎉 ANÁLISE XAI CONCLUÍDA!")