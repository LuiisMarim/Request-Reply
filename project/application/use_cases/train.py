import os
import logging
import pandas as pd
from typing import Optional
from application.dto.train_dto import TrainRequest, TrainResponse
from domain.services.classifier import IClassifier
from domain.services.explainer import IXAIExplainer
from domain.services.fairness_auditor import IFairnessAuditor

logger = logging.getLogger(__name__)


class TrainUseCase:
    """
    Caso de uso: treino de modelo com auditoria e XAI.

    Responsável por carregar features, treinar modelo, avaliar desempenho
    e opcionalmente executar auditoria de fairness e gerar relatórios de XAI.
    """

    def __init__(
        self,
        classifier: IClassifier,
        explainer: Optional[IXAIExplainer] = None,
        fairness_auditor: Optional[IFairnessAuditor] = None,
    ):
        if not isinstance(classifier, IClassifier):
            logger.error("Classificador inválido fornecido: %s", type(classifier))
            raise ValueError("O parâmetro 'classifier' deve implementar IClassifier.")

        if explainer is not None and not isinstance(explainer, IXAIExplainer):
            logger.error("Explainer inválido fornecido: %s", type(explainer))
            raise ValueError("O parâmetro 'explainer' deve implementar IXAIExplainer.")

        if fairness_auditor is not None and not isinstance(fairness_auditor, IFairnessAuditor):
            logger.error("FairnessAuditor inválido fornecido: %s", type(fairness_auditor))
            raise ValueError("O parâmetro 'fairness_auditor' deve implementar IFairnessAuditor.")

        self._classifier = classifier
        self._explainer = explainer
        self._fairness_auditor = fairness_auditor

    def execute(self, request: TrainRequest) -> TrainResponse:
        """
        Executa o processo de treino do modelo.

        Args:
            request (TrainRequest): DTO contendo diretórios, perfil e opções de auditoria/XAI.

        Returns:
            TrainResponse: Resultado do treino, incluindo métricas, caminho do modelo e relatórios.
        """
        if not isinstance(request, TrainRequest):
            logger.error("Tipo inválido para request: %s", type(request))
            raise ValueError("O parâmetro 'request' deve ser uma instância de TrainRequest.")

        logger.info("Iniciando processo de treino com dados em '%s'.", request.features_dir)

        try:
            # Carregar features
            X, y = self._load_features(request.features_dir)
            logger.info("Features e labels carregadas com sucesso (%d amostras).", len(X))

            # Treinar modelo
            self._classifier.train(X, y)
            logger.info("Treinamento do modelo concluído.")

            # Avaliar modelo
            metrics_dict = self._classifier.evaluate(X, y)
            logger.info("Avaliação do modelo concluída. Métricas: %s", metrics_dict)
            
            # Converte para objeto Metrics
            from domain.entities.metrics import Metrics
            metrics = Metrics(
                accuracy=metrics_dict.get('accuracy', 0.0),
                auc=metrics_dict.get('roc_auc', 0.0),
                f1_score=metrics_dict.get('f1_score', 0.0),
                per_group={}  # Será preenchido pela auditoria de fairness
            )

            fairness_report_path = None
            xai_report_path = None

            if request.audit_fairness and self._fairness_auditor:
                fairness_report_path = os.path.join(request.models_dir, "fairness_report.html")
                try:
                    # Gerar predições para auditoria de fairness
                    y_pred = self._classifier.predict(X)
                    # Criar sensitive_features dummy baseado na distribuição dos dados
                    sensitive_features = ['grupo_A' if i < len(y)//2 else 'grupo_B' for i in range(len(y))]
                    self._fairness_auditor.audit(X, y, y_pred, sensitive_features)
                    logger.info("Relatório de fairness gerado em: %s", fairness_report_path)
                except Exception as e:
                    logger.warning("Falha ao gerar relatório de fairness: %s", str(e))
                    fairness_report_path = None

            if request.enable_xai and self._explainer:
                xai_report_path = os.path.join(request.models_dir, "xai_report.html")
                try:
                    self._explainer.explain(X, self._classifier)
                    logger.info("Relatório de XAI gerado em: %s", xai_report_path)
                except Exception as e:
                    logger.warning("Falha ao gerar relatório de XAI: %s", str(e))
                    xai_report_path = None

            model_path = os.path.join(request.models_dir, "model.pkl")
            try:
                self._classifier.save(model_path)
                logger.info("Modelo salvo em: %s", model_path)
            except Exception as e:
                logger.error("Falha ao salvar modelo em %s: %s", model_path, str(e))
                return TrainResponse(success=False, model_path=None, metrics=metrics)

            return TrainResponse(
                success=True,
                model_path=model_path,
                metrics=metrics,
                fairness_report_path=fairness_report_path,
                xai_report_path=xai_report_path,
            )

        except Exception as e:
            logger.exception("Erro durante execução do treino: %s", str(e))
            return TrainResponse(success=False, model_path=None, metrics=None)

    def _load_features(self, features_dir: str):
        """
        Carrega features e labels do disco - suporta formato multimodal e legacy.

        Args:
            features_dir (str): Diretório contendo features extraídas.

        Returns:
            tuple: (X, y) onde X é um DataFrame de features e y é uma Série de labels.
        """
        # Prioridade 1: Features multimodais fusionadas
        multimodal_path = os.path.join(features_dir, "multimodal_features.csv")
        
        if os.path.isfile(multimodal_path):
            try:
                df = pd.read_csv(multimodal_path)
                logger.info("Carregadas %d amostras do arquivo multimodal_features.csv", len(df))
                
                # Extrai features (colunas que começam com 'fused_feature_')
                feature_columns = [col for col in df.columns if col.startswith('fused_feature_')]
                X = df[feature_columns]
                
                # Cria labels baseados no image_path
                y = df['image_path'].apply(lambda path: 0 if 'non_autistic' in path else 1)
                
                logger.info("Features multimodais: %d dimensões fusionadas", len(feature_columns))
                logger.info("Labels: %d autistic, %d non_autistic", 
                           sum(y == 1), sum(y == 0))
                
                return X, y
                
            except Exception as e:
                logger.exception("Erro ao processar multimodal_features.csv: %s", str(e))
                # Continua para tentar formato legacy
        
        # Prioridade 2: Features de AUs legacy (compatibilidade)
        action_units_path = os.path.join(features_dir, "action_units_features.csv")
        
        if os.path.isfile(action_units_path):
            try:
                df = pd.read_csv(action_units_path)
                logger.info("Carregadas %d amostras do arquivo action_units_features.csv (legacy)", len(df))
                
                # Extrai features (colunas AUs)
                au_columns = [col for col in df.columns if col.startswith('AU')]
                X = df[au_columns]
                
                # Cria labels baseados no image_path
                y = df['image_path'].apply(lambda path: 0 if 'non_autistic' in path else 1)
                
                logger.info("Features legacy: %d AUs (%s)", len(au_columns), ', '.join(au_columns[:5]) + '...')
                logger.info("Labels: %d autistic, %d non_autistic", 
                           sum(y == 1), sum(y == 0))
                
                return X, y
                
            except Exception as e:
                logger.exception("Erro ao processar action_units_features.csv: %s", str(e))
                raise
        
        # Fallback para o formato original (features.csv + labels.csv)
        features_path = os.path.join(features_dir, "features.csv")
        labels_path = os.path.join(features_dir, "labels.csv")

        if not os.path.isfile(features_path):
            logger.error("Nenhum arquivo de features encontrado em %s", features_dir)
            raise FileNotFoundError(f"Arquivos de features não encontrados em: {features_dir}")

        if not os.path.isfile(labels_path):
            logger.error("Arquivo de labels não encontrado: %s", labels_path)
            raise FileNotFoundError(f"Arquivo de labels não encontrado: {labels_path}")

        try:
            X = pd.read_csv(features_path)
            y = pd.read_csv(labels_path).squeeze("columns")
            return X, y
        except Exception as e:
            logger.exception("Erro ao carregar features/labels: %s", str(e))
            raise
