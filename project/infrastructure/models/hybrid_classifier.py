"""
Classificador híbrido TEA Biomarker: RandomForest + MLP em paralelo.
Implementa arquitetura conforme especificação com fusion e calibração.
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None

from domain.services.classifier import IClassifier

logger = logging.getLogger(__name__)


class MLPRefiner(nn.Module):
    """
    MLP Refiner para capturar não-linearidades complexas.
    Complementa o RandomForest baseline.
    """
    
    def __init__(self, input_dim: int, hidden_dims: list = None):
        super(MLPRefiner, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [512, 256, 128, 64]
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        # Camada de saída para probabilidades
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)


class HybridTEAClassifier(IClassifier):
    """
    Classificador híbrido TEA: RandomForest (baseline) + MLP (refiner) em paralelo.
    
    Arquitetura:
    - RandomForest: Baseline explicável com feature importance
    - MLP: Refinador para não-linearidades complexas  
    - Ensemble: Combina predições com pesos adaptativos
    - Calibração: Probabilidades calibradas (Platt/Isotonic)
    """
    
    def __init__(
        self,
        rf_params: Dict[str, Any] = None,
        mlp_params: Dict[str, Any] = None,
        ensemble_strategy: str = "weighted_average",
        calibration_method: str = "sigmoid",
        device: str = "cpu",
        random_state: int = 42
    ):
        """
        Inicializa classificador híbrido.
        
        Args:
            rf_params: Parâmetros do RandomForest
            mlp_params: Parâmetros do MLP
            ensemble_strategy: Estratégia de ensemble ('weighted_average', 'stacking')
            calibration_method: Método de calibração ('sigmoid', 'isotonic')
            device: Device para MLP ('cpu' ou 'cuda')
            random_state: Seed para reprodutibilidade
        """
        self.rf_params = rf_params or {
            'n_estimators': 500,
            'max_depth': None,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': random_state
        }
        
        self.mlp_params = mlp_params or {
            'hidden_dims': [512, 256, 128, 64],
            'batch_size': 32,
            'epochs': 100,
            'learning_rate': 0.001,
            'weight_decay': 1e-4
        }
        
        self.ensemble_strategy = ensemble_strategy
        self.calibration_method = calibration_method
        self.device = device
        self.random_state = random_state
        
        # Componentes do modelo
        self.rf_model = None
        self.mlp_model = None
        self.rf_calibrated = None
        self.ensemble_weights = None
        self.feature_scaler = None
        
        # Controle de treinamento
        self.is_trained = False
        self.input_dim = None
        
        logger.info("HybridTEAClassifier inicializado (device=%s, ensemble=%s)", 
                   device, ensemble_strategy)

    def train(self, X: Any, y: Any) -> None:
        """
        Treina classificador híbrido em paralelo (RF + MLP).
        
        Args:
            X: Features de entrada (DataFrame ou array)
            y: Labels de saída (Series ou array)
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
            
        X = X.astype(np.float32)
        y = y.astype(np.int32)
        
        self.input_dim = X.shape[1]
        
        logger.info("Iniciando treinamento híbrido: %d amostras, %d features", 
                   X.shape[0], X.shape[1])
        
        # 1. Treina RandomForest (baseline explicável)
        logger.info("Treinando RandomForest baseline...")
        self.rf_model = RandomForestClassifier(**self.rf_params)
        self.rf_model.fit(X, y)
        
        # Calibra RandomForest
        self.rf_calibrated = CalibratedClassifierCV(
            self.rf_model, 
            method=self.calibration_method, 
            cv=5
        )
        self.rf_calibrated.fit(X, y)
        
        rf_score = cross_val_score(self.rf_model, X, y, cv=5, scoring='roc_auc').mean()
        logger.info("RandomForest treinado - AUC: %.4f", rf_score)
        
        # 2. Treina MLP (refiner) se disponível
        mlp_score = 0.0
        if TORCH_AVAILABLE and torch is not None:
            logger.info("Treinando MLP refiner...")
            mlp_score = self._train_mlp(X, y)
            logger.info("MLP refiner treinado - AUC: %.4f", mlp_score)
        else:
            logger.warning("PyTorch não disponível - usando apenas RandomForest")
        
        # 3. Determina pesos de ensemble baseado no desempenho
        self.ensemble_weights = self._calculate_ensemble_weights(rf_score, mlp_score)
        
        logger.info("Pesos de ensemble: RF=%.3f, MLP=%.3f", 
                   self.ensemble_weights['rf'], self.ensemble_weights['mlp'])
        
        self.is_trained = True
        logger.info("Treinamento híbrido concluído com sucesso")

    def _train_mlp(self, X: np.ndarray, y: np.ndarray) -> float:
        """Treina o MLP refiner."""
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        
        # Normaliza features para MLP
        self.feature_scaler = StandardScaler()
        X_scaled = self.feature_scaler.fit_transform(X)
        
        # Split para validação
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Converte para tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.reshape(-1, 1)).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val.reshape(-1, 1)).to(self.device)
        
        # Cria modelo MLP
        self.mlp_model = MLPRefiner(
            input_dim=self.input_dim,
            hidden_dims=self.mlp_params['hidden_dims']
        ).to(self.device)
        
        # Otimizador e loss
        optimizer = optim.Adam(
            self.mlp_model.parameters(),
            lr=self.mlp_params['learning_rate'],
            weight_decay=self.mlp_params['weight_decay']
        )
        criterion = nn.BCELoss()
        
        # Dataset e DataLoader
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.mlp_params['batch_size'], 
            shuffle=True
        )
        
        # Training loop com AMP (Mixed Precision)
        best_val_auc = 0.0
        
        for epoch in range(self.mlp_params['epochs']):
            self.mlp_model.train()
            total_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.mlp_model(batch_X)
                loss = criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            # Validação periódica
            if (epoch + 1) % 20 == 0:
                self.mlp_model.eval()
                with torch.no_grad():
                    val_outputs = self.mlp_model(X_val_tensor)
                    val_probs = val_outputs.cpu().numpy().flatten()
                    
                    from sklearn.metrics import roc_auc_score
                    val_auc = roc_auc_score(y_val, val_probs)
                    
                    if val_auc > best_val_auc:
                        best_val_auc = val_auc
                    
                    logger.debug("Epoch %d/%d - Loss: %.4f, Val AUC: %.4f", 
                               epoch+1, self.mlp_params['epochs'], 
                               total_loss/len(train_loader), val_auc)
        
        return best_val_auc

    def _calculate_ensemble_weights(self, rf_score: float, mlp_score: float) -> Dict[str, float]:
        """Calcula pesos adaptativos baseado no desempenho individual."""
        if mlp_score == 0.0:  # MLP não disponível
            return {'rf': 1.0, 'mlp': 0.0}
        
        # Pesos baseados no desempenho relativo
        total_score = rf_score + mlp_score
        rf_weight = rf_score / total_score
        mlp_weight = mlp_score / total_score
        
        # Suaviza para evitar extremos
        rf_weight = max(0.3, min(0.7, rf_weight))
        mlp_weight = 1.0 - rf_weight
        
        return {'rf': rf_weight, 'mlp': mlp_weight}

    def predict(self, X: Any) -> np.ndarray:
        """
        Predições do ensemble híbrido.
        
        Args:
            X: Features de entrada
            
        Returns:
            Array de probabilidades para classe positiva
        """
        if not self.is_trained:
            raise RuntimeError("Modelo não foi treinado. Chame train() primeiro.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = X.astype(np.float32)
        
        # Predições do RandomForest
        rf_probs = self.rf_calibrated.predict_proba(X)[:, 1]
        
        # Predições do MLP (se disponível)
        mlp_probs = np.zeros_like(rf_probs)
        if self.mlp_model is not None and self.feature_scaler is not None:
            X_scaled = self.feature_scaler.transform(X)
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            
            self.mlp_model.eval()
            with torch.no_grad():
                mlp_outputs = self.mlp_model(X_tensor)
                mlp_probs = mlp_outputs.cpu().numpy().flatten()
        
        # Ensemble final
        ensemble_probs = (
            self.ensemble_weights['rf'] * rf_probs + 
            self.ensemble_weights['mlp'] * mlp_probs
        )
        
        return ensemble_probs

    def predict_proba(self, X: Any) -> np.ndarray:
        """
        Probabilidades calibradas do ensemble.
        
        Returns:
            Array shape (n_samples, 2) com probabilidades [neg, pos]
        """
        pos_probs = self.predict(X)
        neg_probs = 1.0 - pos_probs
        
        return np.column_stack([neg_probs, pos_probs])

    def evaluate(self, X: Any, y: Any) -> Dict[str, float]:
        """
        Avalia desempenho do classificador híbrido.
        
        Args:
            X: Features de teste
            y: Labels verdadeiros
            
        Returns:
            Dicionário com métricas de avaliação
        """
        if not self.is_trained:
            raise RuntimeError("Modelo não foi treinado. Chame train() primeiro.")
        
        if isinstance(y, pd.Series):
            y = y.values
        
        # Predições
        y_probs = self.predict(X)
        y_pred = (y_probs >= 0.5).astype(int)
        
        # Calcula métricas
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1_score': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_probs)
        }
        
        # Métricas individuais dos componentes
        if self.rf_calibrated:
            rf_probs = self.rf_calibrated.predict_proba(X.values if isinstance(X, pd.DataFrame) else X)[:, 1]
            metrics['rf_auc'] = roc_auc_score(y, rf_probs)
        
        if self.mlp_model is not None:
            # MLP individual seria mais complexo, mantém apenas ensemble por ora
            pass
        
        # Feature importance do RandomForest
        if self.rf_model:
            metrics['feature_importance'] = self.rf_model.feature_importances_.tolist()
        
        logger.info("Métricas de avaliação: AUC=%.4f, F1=%.4f, Accuracy=%.4f", 
                   metrics['roc_auc'], metrics['f1_score'], metrics['accuracy'])
        
        return metrics

    def save(self, model_path: str) -> None:
        """
        Salva modelo híbrido completo.
        
        Args:
            model_path: Caminho para salvar o modelo
        """
        if not self.is_trained:
            raise RuntimeError("Modelo não foi treinado. Chame train() primeiro.")
        
        # Prepara dados para salvar
        model_data = {
            'rf_model': self.rf_model,
            'rf_calibrated': self.rf_calibrated,
            'feature_scaler': self.feature_scaler,
            'ensemble_weights': self.ensemble_weights,
            'input_dim': self.input_dim,
            'rf_params': self.rf_params,
            'mlp_params': self.mlp_params,
            'ensemble_strategy': self.ensemble_strategy,
            'calibration_method': self.calibration_method,
            'device': self.device,
            'random_state': self.random_state,
            'is_trained': True
        }
        
        # Salva componentes sklearn
        joblib.dump(model_data, model_path)
        
        # Salva MLP separadamente se existir
        if self.mlp_model is not None:
            mlp_path = model_path.replace('.pkl', '_mlp.pth')
            torch.save(self.mlp_model.state_dict(), mlp_path)
            logger.info("MLP salvo em: %s", mlp_path)
        
        logger.info("Modelo híbrido salvo em: %s", model_path)

    def load(self, model_path: str) -> None:
        """
        Carrega modelo híbrido completo.
        
        Args:
            model_path: Caminho do modelo salvo
        """
        # Carrega componentes sklearn
        model_data = joblib.load(model_path)
        
        self.rf_model = model_data['rf_model']
        self.rf_calibrated = model_data['rf_calibrated']
        self.feature_scaler = model_data.get('feature_scaler')
        self.ensemble_weights = model_data['ensemble_weights']
        self.input_dim = model_data['input_dim']
        self.rf_params = model_data['rf_params']
        self.mlp_params = model_data['mlp_params']
        self.ensemble_strategy = model_data['ensemble_strategy']
        self.calibration_method = model_data['calibration_method']
        self.device = model_data['device']
        self.random_state = model_data['random_state']
        self.is_trained = model_data['is_trained']
        
        # Carrega MLP se existir
        mlp_path = model_path.replace('.pkl', '_mlp.pth')
        if os.path.exists(mlp_path) and TORCH_AVAILABLE:
            self.mlp_model = MLPRefiner(
                input_dim=self.input_dim,
                hidden_dims=self.mlp_params['hidden_dims']
            ).to(self.device)
            self.mlp_model.load_state_dict(torch.load(mlp_path, map_location=self.device))
            logger.info("MLP carregado de: %s", mlp_path)
        else:
            self.mlp_model = None
            logger.warning("MLP não encontrado ou PyTorch indisponível")
        
        logger.info("Modelo híbrido carregado de: %s", model_path)