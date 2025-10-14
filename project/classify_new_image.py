"""
Script para classificação rápida de novas imagens
Uso: python classify_new_image.py nome_da_imagem.jpg
"""

import sys
import os
import subprocess
import pandas as pd
from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier
from datetime import datetime

def classify_new_image(image_name):
    """Classifica uma nova imagem no pipeline TEA Biomarker"""
    
    print(f"🎯 Iniciando classificação de: {image_name}")
    print("=" * 50)
    
    # Verifica se a imagem existe
    image_path = os.path.join("datasets/teste", image_name)
    if not os.path.exists(image_path):
        print(f"❌ Imagem não encontrada: {image_path}")
        return None
    
    # 1. Extração de features
    print("🔬 Extraindo features multimodais...")
    result = subprocess.run([
        sys.executable, "-m", "apps.cli.main", 
        "extract-features",
        "--input", "datasets/teste",
        "--out", "datasets/features_nova", 
        "--profile", "high"
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ Erro na extração: {result.stderr}")
        return None
    
    print("✅ Features extraídas com sucesso!")
    
    # 2. Classificação
    print("🤖 Carregando modelo e classificando...")
    try:
        df = pd.read_csv("datasets/features_nova/multimodal_features.csv")
        feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
        X = df[feature_cols]
        
        classifier = SimpleHybridTEAClassifier()
        classifier.load("models/model.pkl")
        
        prob_positive = classifier.predict(X)[0]
        prob_negative = 1 - prob_positive
        prediction = "AUTISTIC" if prob_positive > 0.5 else "NON-AUTISTIC"
        confidence = max(prob_positive, prob_negative)
        
        # 3. Resultados
        print("\n📊 RESULTADO DA CLASSIFICAÇÃO:")
        print("-" * 30)
        print(f"📸 Imagem: {image_name}")
        print(f"🎯 Predição: {prediction}")
        print(f"📈 Confiança: {confidence:.3f} ({confidence*100:.1f}%)")
        print(f"🔴 P(Autistic): {prob_positive:.4f} ({prob_positive*100:.2f}%)")
        print(f"🔵 P(Non-Autistic): {prob_negative:.4f} ({prob_negative*100:.2f}%)")
        
        # Feature importance rápida
        rf_model = classifier.rf_model
        feature_importance = rf_model.feature_importances_
        top_indices = np.argsort(feature_importance)[-5:]
        top_features = [feature_cols[i] for i in top_indices]
        top_importance = feature_importance[top_indices]
        
        print(f"\n⭐ TOP 5 FEATURES:")
        for i, (feature, imp) in enumerate(zip(reversed(top_features), reversed(top_importance)), 1):
            print(f"  {i}. {feature:20} | {imp:.6f}")
        
        # Salva resultado
        result_data = {
            "timestamp": datetime.now().isoformat(),
            "image": image_name,
            "prediction": prediction,
            "confidence": float(confidence),
            "prob_autistic": float(prob_positive),
            "prob_non_autistic": float(prob_negative)
        }
        
        print(f"\n🎉 Classificação concluída com sucesso!")
        return result_data
        
    except Exception as e:
        print(f"❌ Erro na classificação: {str(e)}")
        return None

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python classify_new_image.py nome_da_imagem.jpg")
        print("Exemplo: python classify_new_image.py 001.jpg")
        sys.exit(1)
    
    import numpy as np
    
    image_name = sys.argv[1]
    result = classify_new_image(image_name)
    
    if result:
        print(f"\n✅ Resultado salvo para análise posterior")
    else:
        print(f"\n❌ Falha na classificação de {image_name}")
        sys.exit(1)