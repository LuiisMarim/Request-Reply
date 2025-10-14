from __future__ import annotations

import os
import logging
from typing import Dict
import numpy as np
import pandas as pd
import cv2
import glob
from domain.services.au_extractor import IAUExtractorService

logger = logging.getLogger(__name__)


class MockAUExtractor(IAUExtractorService):
    """
    Extrator de Action Units Mock para desenvolvimento e testes.
    
    Gera AUs sintéticas baseadas em análise de imagem básica.
    Para produção, deve ser substituído por OpenFace, Py-Feat ou MediaPipe.
    """

    def __init__(self, openface_bin: str = None) -> None:
        """Inicializa o extrator mock."""
        logger.warning("Usando MockAUExtractor - apenas para desenvolvimento!")

    def extract(self, input_dir: str, output_dir: str, profile: str) -> bool:
        """
        Extrai AUs mock de todas as imagens em input_dir.

        Args:
            input_dir (str): Diretório com imagens.
            output_dir (str): Diretório para salvar features extraídas.
            profile (str): Perfil de execução.

        Returns:
            bool: True se todas as extrações foram bem-sucedidas.
        """
        input_dir = os.path.abspath(input_dir)
        output_dir = os.path.abspath(output_dir)
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Busca todas as imagens recursivamente
        image_paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))
        
        if not image_paths:
            logger.warning("Nenhuma imagem encontrada em %s", input_dir)
            return True
        
        logger.info("Processando %d imagens com MockAUExtractor", len(image_paths))
        
        all_features = []
        success_count = 0
        
        for img_path in image_paths:
            try:
                # Carrega a imagem
                image = cv2.imread(img_path)
                if image is None:
                    logger.warning("Não foi possível carregar a imagem: %s", img_path)
                    continue
                
                # Extrai AUs mock
                aus = self.extract_single(image, os.path.basename(img_path))
                
                # Adiciona metadados
                feature_row = {
                    'image_path': os.path.relpath(img_path, input_dir),
                    'image_name': os.path.basename(img_path),
                    **aus
                }
                all_features.append(feature_row)
                success_count += 1
                
                if success_count % 100 == 0:
                    logger.info("Processadas %d imagens...", success_count)
                    
            except Exception as e:
                logger.error("Falha ao processar %s: %s", img_path, str(e))
        
        # Salva todas as features em um único arquivo
        if all_features:
            features_df = pd.DataFrame(all_features)
            
            # Salva CSV
            csv_path = os.path.join(output_dir, "action_units_features.csv")
            features_df.to_csv(csv_path, index=False)
            
            # Salva Parquet (mais eficiente)
            parquet_path = os.path.join(output_dir, "action_units_features.parquet")
            features_df.to_parquet(parquet_path, index=False)
            
            # Estatísticas
            stats = {
                'total_images': len(image_paths),
                'successful_extractions': success_count,
                'failed_extractions': len(image_paths) - success_count,
                'success_rate': success_count / len(image_paths) * 100,
                'au_columns': [col for col in features_df.columns if col.startswith('AU')],
                'mean_intensities': features_df.select_dtypes(include=[np.number]).mean().to_dict()
            }
            
            # Salva estatísticas
            stats_path = os.path.join(output_dir, "extraction_stats.json")
            import json
            with open(stats_path, 'w') as f:
                json.dump(stats, f, indent=2, default=str)
            
            logger.info("Extração concluída: %d/%d imagens processadas (%.1f%%)", 
                       success_count, len(image_paths), stats['success_rate'])
            logger.info("Features salvas em: %s", csv_path)
            
        return success_count > 0
    
    def extract_single(self, image: np.ndarray, image_name: str = "input.png") -> Dict[str, float]:
        """
        Extrai AUs mock baseadas em análise básica da imagem.

        Args:
            image (np.ndarray): Imagem de entrada no formato NumPy (H, W, C).
            image_name (str): Nome da imagem para logging.

        Returns:
            Dict[str, float]: Dicionário AU -> intensidade mock (0-5).
        """
        if not isinstance(image, np.ndarray) or image.ndim != 3:
            raise ValueError("A entrada deve ser uma imagem NumPy com 3 dimensões (H, W, C).")

        h, w, c = image.shape
        
        # Converte para grayscale para análise
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Análise básica da imagem para gerar features mock
        # Em produção, aqui seria a chamada para OpenFace/MediaPipe/Py-Feat
        
        # Calcula algumas métricas básicas
        brightness = np.mean(gray)
        contrast = np.std(gray)
        
        # Normaliza para 0-1
        brightness_norm = brightness / 255.0
        contrast_norm = min(contrast / 50.0, 1.0)
        
        # Gera seed baseada no nome da imagem para consistência
        np.random.seed(hash(image_name) % 2**32)
        
        # AUs mais comuns no FACS (Facial Action Coding System)
        aus_mock = {
            'AU01': np.random.uniform(0, 2) + brightness_norm,      # Inner Brow Raiser
            'AU02': np.random.uniform(0, 2) + contrast_norm,       # Outer Brow Raiser  
            'AU04': np.random.uniform(0, 3),                       # Brow Lowerer
            'AU05': np.random.uniform(0, 2),                       # Upper Lid Raiser
            'AU06': np.random.uniform(0, 3) + brightness_norm,     # Cheek Raiser
            'AU07': np.random.uniform(0, 2),                       # Lid Tightener
            'AU09': np.random.uniform(0, 2),                       # Nose Wrinkler
            'AU10': np.random.uniform(0, 2),                       # Upper Lip Raiser
            'AU12': np.random.uniform(0, 4) + contrast_norm,      # Lip Corner Puller
            'AU14': np.random.uniform(0, 2),                       # Dimpler
            'AU15': np.random.uniform(0, 3),                       # Lip Corner Depressor
            'AU17': np.random.uniform(0, 2),                       # Chin Raiser
            'AU20': np.random.uniform(0, 3),                       # Lip Stretcher
            'AU23': np.random.uniform(0, 2),                       # Lip Tightener
            'AU24': np.random.uniform(0, 2),                       # Lip Pressor
            'AU25': np.random.uniform(0, 3),                       # Lips Part
            'AU26': np.random.uniform(0, 2),                       # Jaw Drop
            'AU28': np.random.uniform(0, 2),                       # Lip Suck
        }
        
        # Clipa valores entre 0-5 (escala FACS)
        aus_mock = {k: min(max(v, 0), 5) for k, v in aus_mock.items()}
        
        logger.debug("AUs mock extraídas para %s: %s", image_name, 
                    {k: f"{v:.2f}" for k, v in list(aus_mock.items())[:5]})
        
        return aus_mock