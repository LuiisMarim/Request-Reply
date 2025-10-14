"""
Classificador híbrido simplificado - funcional com RandomForest.
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

# Importações com fallback
try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from domain.services.classifier import IClassifier

logger = logging.getLogger(__name__)


class SimpleHybridTEAClassifier(IClassifier):
    """
    Classificador híbrido simplificado com RandomForest calibrado.
    Interface compatível com a especificação híbrida mas implementação funcional.
    """
    
    def __init__(
        self,
        rf_params: Dict[str, Any] = None,
        calibration_method: str = "sigmoid",
        random_state: int = 42
    ):
        """Inicializa classificador híbrido simplificado."""
        self.rf_params = rf_params or {
            'n_estimators': 500,
            'max_depth': None,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': random_state
        }
        
        self.calibration_method = calibration_method
        self.random_state = random_state
        
        # Componentes do modelo
        self.rf_model = None
        self.rf_calibrated = None
        
        # Estado
        self.is_trained = False
        self.input_dim = None
        
        logger.info("SimpleHybridTEAClassifier inicializado (RF com calibração)")

    def train(self, X: Any, y: Any) -> None:
        """Treina classificador híbrido (RandomForest + Calibração)."""
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
            
        X = X.astype(np.float32)
        y = y.astype(np.int32)
        
        self.input_dim = X.shape[1]
        
        logger.info("Iniciando treinamento híbrido: %d amostras, %d features", 
                   X.shape[0], X.shape[1])
        
        # Treina RandomForest
        logger.info("Treinando RandomForest...")
        self.rf_model = RandomForestClassifier(**self.rf_params)
        self.rf_model.fit(X, y)
        
        # Calibra probabilidades
        logger.info("Calibrando probabilidades...")
        self.rf_calibrated = CalibratedClassifierCV(
            self.rf_model, 
            method=self.calibration_method, 
            cv=5
        )
        self.rf_calibrated.fit(X, y)
        
        # Valida desempenho
        rf_score = cross_val_score(self.rf_model, X, y, cv=5, scoring='roc_auc').mean()
        logger.info("RandomForest treinado - AUC: %.4f", rf_score)
        
        self.is_trained = True
        logger.info("Treinamento híbrido concluído")

    def predict(self, X: Any) -> np.ndarray:
        """Predições calibradas."""
        if not self.is_trained:
            raise RuntimeError("Modelo não foi treinado")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = X.astype(np.float32)
        
        # Retorna probabilidades da classe positiva
        return self.rf_calibrated.predict_proba(X)[:, 1]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Probabilidades para ambas as classes."""
        if not self.is_trained:
            raise RuntimeError("Modelo não foi treinado")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = X.astype(np.float32)
        
        return self.rf_calibrated.predict_proba(X)

    def evaluate(self, X: Any, y: Any) -> Dict[str, float]:
        """Avalia desempenho."""
        if not self.is_trained:
            raise RuntimeError("Modelo não foi treinado")
        
        if isinstance(y, pd.Series):
            y = y.values
        
        # Predições
        y_probs = self.predict(X)
        y_pred = (y_probs >= 0.5).astype(int)
        
        # Métricas
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1_score': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_probs)
        }
        
        # Feature importance do RandomForest
        if self.rf_model:
            metrics['feature_importance'] = self.rf_model.feature_importances_.tolist()
        
        logger.info("Métricas: AUC=%.4f, F1=%.4f, Accuracy=%.4f", 
                   metrics['roc_auc'], metrics['f1_score'], metrics['accuracy'])
        
        return metrics

    def save(self, model_path: str) -> None:
        """Salva modelo completo."""
        if not self.is_trained:
            raise RuntimeError("Modelo não foi treinado")
        
        model_data = {
            'rf_model': self.rf_model,
            'rf_calibrated': self.rf_calibrated,
            'input_dim': self.input_dim,
            'rf_params': self.rf_params,
            'calibration_method': self.calibration_method,
            'random_state': self.random_state,
            'is_trained': True,
            'classifier_type': 'SimpleHybridTEAClassifier'
        }
        
        joblib.dump(model_data, model_path)
        logger.info("Modelo híbrido salvo em: %s", model_path)

    def load(self, model_path: str) -> None:
        """Carrega modelo."""
        model_data = joblib.load(model_path)
        
        self.rf_model = model_data['rf_model']
        self.rf_calibrated = model_data['rf_calibrated']
        self.input_dim = model_data['input_dim']
        self.rf_params = model_data['rf_params']
        self.calibration_method = model_data['calibration_method']
        self.random_state = model_data['random_state']
        self.is_trained = model_data['is_trained']
        
        logger.info("Modelo híbrido carregado de: %s", model_path)