"""
Extrator multimodal simplificado para TEA Biomarker - versão funcional.
"""

from __future__ import annotations

import os
import logging
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import cv2
import glob
import json

from domain.services.au_extractor import IAUExtractorService

logger = logging.getLogger(__name__)


class SimpleMultimodalExtractor(IAUExtractorService):
    """
    Extrator multimodal simplificado que funciona apenas com dependências básicas.
    Simula extração de múltiplas modalidades para validação do pipeline.
    """

    def __init__(self, openface_bin: str = None) -> None:
        """Inicializa extrator multimodal simplificado."""
        logger.info("SimpleMultimodalExtractor inicializado")

    def extract(self, input_dir: str, output_dir: str, profile: str) -> bool:
        """
        Extrai features multimodais simuladas.
        
        Args:
            input_dir: Diretório com imagens
            output_dir: Diretório para salvar features
            profile: Perfil de execução
            
        Returns:
            bool: Sucesso da extração
        """
        input_dir = os.path.abspath(input_dir)
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        
        # Configurações por profile
        config = self._get_profile_config(profile)
        
        # Busca imagens
        image_paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))
        
        if not image_paths:
            logger.warning("Nenhuma imagem encontrada em %s", input_dir)
            return True
        
        logger.info("Processando %d imagens com extração multimodal (profile=%s)", 
                   len(image_paths), profile)
        
        # Arrays para features multimodais
        all_aus = []
        all_microexps = []
        all_embeddings = []
        all_fuzzy = []
        metadata = []
        
        success_count = 0
        
        for img_path in image_paths:
            try:
                image = cv2.imread(img_path)
                if image is None:
                    continue
                
                # Simula diferentes modalidades
                aus = self._extract_mock_aus(image)
                microexps = self._extract_mock_microexpressions(image)
                embeddings = self._extract_mock_embeddings(image, config)
                fuzzy_features = self._generate_mock_fuzzy_features(aus, microexps)
                
                all_aus.append(aus)
                all_microexps.append(microexps)
                all_embeddings.append(embeddings)
                all_fuzzy.append(fuzzy_features)
                
                metadata.append({
                    'image_path': os.path.relpath(img_path, input_dir),
                    'image_name': os.path.basename(img_path),
                    'success': True
                })
                
                success_count += 1
                
                if success_count % 100 == 0:
                    logger.info("Processadas %d imagens...", success_count)
                    
            except Exception as e:
                logger.error("Falha ao processar %s: %s", img_path, str(e))
                continue
        
        if success_count > 0:
            self._save_multimodal_features(
                output_dir, all_aus, all_microexps, all_embeddings, 
                all_fuzzy, metadata, config
            )
            logger.info("Extração multimodal concluída: %d amostras", success_count)
            return True
        else:
            logger.error("Nenhuma amostra processada")
            return False

    def _get_profile_config(self, profile: str) -> Dict:
        """Configurações por perfil."""
        configs = {
            "low": {"au_dims": 12, "microexp_dims": 6, "embedding_dims": 256, "fuzzy_dims": 15},
            "medium": {"au_dims": 18, "microexp_dims": 8, "embedding_dims": 512, "fuzzy_dims": 20},
            "high": {"au_dims": 25, "microexp_dims": 12, "embedding_dims": 1024, "fuzzy_dims": 30}
        }
        return configs.get(profile, configs["medium"])

    def _extract_mock_aus(self, image: np.ndarray) -> np.ndarray:
        """Extrai AUs baseado em propriedades da imagem."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Propriedades básicas da imagem
        brightness = np.mean(gray) / 255.0
        contrast = np.std(gray) / 255.0
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Simula 17 Action Units com variação realística
        base_aus = np.random.uniform(0, 5, 17)
        
        # Modula baseado em propriedades da imagem
        base_aus[0] *= brightness        # AU01 (Inner Brow Raiser)
        base_aus[1] *= contrast         # AU02 (Outer Brow Raiser)  
        base_aus[6] *= edge_density     # AU07 (Lid Tightener)
        base_aus[12] *= (1 - brightness) # AU13 (Cheek Puffer)
        
        return base_aus

    def _extract_mock_microexpressions(self, image: np.ndarray) -> np.ndarray:
        """Simula extração de microexpressões via propriedades de textura."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calcula gradientes para simular optical flow
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Estatísticas dos gradientes como proxy para microexpressões
        microexp_features = np.array([
            np.mean(np.abs(grad_x)),
            np.mean(np.abs(grad_y)),
            np.std(grad_x),
            np.std(grad_y),
            np.mean(grad_x * grad_y),
            np.percentile(np.abs(grad_x), 90),
            np.percentile(np.abs(grad_y), 90),
            np.sum((np.abs(grad_x) + np.abs(grad_y)) > 50) / gray.size
        ])
        
        # Normaliza para [0, 1]
        return microexp_features / (np.max(microexp_features) + 1e-6)

    def _extract_mock_embeddings(self, image: np.ndarray, config: Dict) -> np.ndarray:
        """Simula embeddings baseado em histogramas de cor e textura."""
        # Redimensiona para tamanho padrão
        resized = cv2.resize(image, (128, 128))
        
        # Histogramas de cor por canal
        hist_b = cv2.calcHist([resized], [0], None, [32], [0, 256])
        hist_g = cv2.calcHist([resized], [1], None, [32], [0, 256])
        hist_r = cv2.calcHist([resized], [2], None, [32], [0, 256])
        
        # Combina histogramas
        color_features = np.concatenate([hist_b.flatten(), hist_g.flatten(), hist_r.flatten()])
        
        # Adiciona features de textura
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        texture_features = np.array([
            np.mean(gray), np.std(gray),
            np.mean(np.abs(np.diff(gray, axis=0))),
            np.mean(np.abs(np.diff(gray, axis=1)))
        ])
        
        # Combina e ajusta para dimensão desejada
        combined = np.concatenate([color_features, texture_features])
        
        # Reduz/expande para dimensão configurada
        target_dim = config["embedding_dims"]
        if len(combined) > target_dim:
            # Subamostragem
            indices = np.linspace(0, len(combined)-1, target_dim, dtype=int)
            embeddings = combined[indices]
        else:
            # Repetição/padding
            repeats = target_dim // len(combined) + 1
            embeddings = np.tile(combined, repeats)[:target_dim]
        
        return embeddings.astype(np.float32)

    def _generate_mock_fuzzy_features(self, aus: np.ndarray, microexps: np.ndarray) -> np.ndarray:
        """Gera features fuzzy categorizando AUs e microexpressões."""
        # Categoriza AUs em 3 níveis: low (0-1.5), medium (1.5-3.5), high (3.5-5)
        au_categories = np.digitize(aus, bins=[0, 1.5, 3.5, 5.0]) - 1
        au_categories = np.clip(au_categories, 0, 2)  # Garante [0, 1, 2]
        
        # Categoriza microexpressões em 3 níveis
        microexp_categories = np.digitize(microexps, bins=[0, 0.33, 0.67, 1.0]) - 1
        microexp_categories = np.clip(microexp_categories, 0, 2)
        
        # Combina categorias
        fuzzy_features = np.concatenate([au_categories, microexp_categories])
        
        return fuzzy_features.astype(np.float32)

    def _save_multimodal_features(
        self, 
        output_dir: str, 
        all_aus: List[np.ndarray],
        all_microexps: List[np.ndarray], 
        all_embeddings: List[np.ndarray],
        all_fuzzy: List[np.ndarray],
        metadata: List[Dict],
        config: Dict
    ) -> None:
        """Salva features multimodais conforme especificação."""
        
        # Converte para arrays numpy
        au_array = np.array(all_aus)
        microexp_array = np.array(all_microexps) 
        embedding_array = np.array(all_embeddings)
        fuzzy_array = np.array(all_fuzzy)
        
        # Salva arrays individuais (conforme especificação)
        np.save(os.path.join(output_dir, "au_intensities.npy"), au_array)
        np.save(os.path.join(output_dir, "microexpressions.npy"), microexp_array)
        np.save(os.path.join(output_dir, "embeddings.npy"), embedding_array)
        np.save(os.path.join(output_dir, "fuzzy_features.npy"), fuzzy_array)
        
        # Aplica fusion attention simplificada
        fused_features = self._apply_simple_fusion(
            au_array, microexp_array, embedding_array, fuzzy_array
        )
        np.save(os.path.join(output_dir, "fused_features.npy"), fused_features)
        
        # Salva formato CSV para compatibilidade
        self._save_csv_format(output_dir, fused_features, metadata)
        
        # Salva estatísticas
        stats = {
            "total_samples": len(metadata),
            "au_shape": au_array.shape,
            "microexp_shape": microexp_array.shape, 
            "embedding_shape": embedding_array.shape,
            "fuzzy_shape": fuzzy_array.shape,
            "fused_shape": fused_features.shape,
            "config": config,
            "extractor_type": "SimpleMultimodalExtractor"
        }
        
        with open(os.path.join(output_dir, "extraction_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)

    def _apply_simple_fusion(
        self,
        aus: np.ndarray,
        microexps: np.ndarray,
        embeddings: np.ndarray,
        fuzzy: np.ndarray
    ) -> np.ndarray:
        """
        Aplica fusão simples com pesos fixos por modalidade.
        """
        # Pesos de atenção por modalidade
        attention_weights = {
            "aus": 0.4,        # Action Units - alta importância
            "microexps": 0.2,  # Microexpressões - média importância
            "embeddings": 0.3, # Embeddings - alta importância
            "fuzzy": 0.1       # Fuzzy - baixa importância
        }

        # Normalização simples (min-max para evitar problemas com 1 amostra)
        def simple_normalize(X):
            if X.shape[0] == 1:
                # Para 1 amostra, apenas aplica normalização min-max simples
                X_min = np.min(X, axis=1, keepdims=True)
                X_max = np.max(X, axis=1, keepdims=True)
                X_range = X_max - X_min
                X_range = np.where(X_range == 0, 1, X_range)  # Evita divisão por zero
                return (X - X_min) / X_range
            else:
                # Para múltiplas amostras, usa z-score
                mean = np.mean(X, axis=0, keepdims=True)
                std = np.std(X, axis=0, keepdims=True)
                std = np.where(std == 0, 1, std)  # Evita divisão por zero
                return (X - mean) / std

        # Normaliza cada modalidade
        aus_norm = simple_normalize(aus)
        microexps_norm = simple_normalize(microexps)
        embeddings_norm = simple_normalize(embeddings)
        fuzzy_norm = simple_normalize(fuzzy)

        # Aplica pesos de atenção
        weighted_aus = aus_norm * attention_weights["aus"]
        weighted_microexps = microexps_norm * attention_weights["microexps"]
        weighted_embeddings = embeddings_norm * attention_weights["embeddings"]
        weighted_fuzzy = fuzzy_norm * attention_weights["fuzzy"]

        # Concatena features fusionadas
        fused_features = np.concatenate([
            weighted_aus, weighted_microexps,
            weighted_embeddings, weighted_fuzzy
        ], axis=1)

        return fused_features

    def _save_csv_format(self, output_dir: str, fused_features: np.ndarray, metadata: List[Dict]) -> None:
        """Salva em formato CSV."""
        # Cria colunas para features fusionadas
        feature_cols = [f"fused_feature_{i:03d}" for i in range(fused_features.shape[1])]
        
        df_features = pd.DataFrame(fused_features, columns=feature_cols)
        df_metadata = pd.DataFrame(metadata)
        
        # Combina metadados com features
        df_combined = pd.concat([df_metadata, df_features], axis=1)
        
        # Salva CSV
        csv_path = os.path.join(output_dir, "multimodal_features.csv")
        df_combined.to_csv(csv_path, index=False)
        
        logger.info("Features multimodais salvas em: %s", csv_path)