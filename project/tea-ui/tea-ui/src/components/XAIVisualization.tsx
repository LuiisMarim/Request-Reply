import React, { useState } from 'react';
import Image from 'next/image';

interface XAIVisualizationProps {
  xaiPlots?: {
    plotsDirectory: string;
    plotsGenerated: string[];
    totalPlots: number;
  };
  results?: any;
}

interface PlotInfo {
  filename: string;
  title: string;
  description: string;
  icon: React.ReactNode;
}

const PLOT_DESCRIPTIONS: Record<string, PlotInfo> = {
  'feature_heatmap.png': {
    filename: 'feature_heatmap.png',
    title: 'Mapa de Calor das Features',
    description: 'Visualização das 50 features mais importantes e seus valores, mostrando a importância relativa de cada característica na decisão.',
    icon: <span className="text-lg">🗺️</span>
  },
  'modality_analysis.png': {
    filename: 'modality_analysis.png', 
    title: 'Análise por Modalidade',
    description: 'Comparação da importância e valores médios entre Action Units, Microexpressões, Embeddings e Features Fuzzy.',
    icon: <span className="text-lg">📊</span>
  },
  'prediction_confidence.png': {
    filename: 'prediction_confidence.png',
    title: 'Confiança da Predição',
    description: 'Visualização da confiança do modelo na classificação TEA vs. Não-TEA com indicador de nível de certeza.',
    icon: <span className="text-lg">🎯</span>
  },
  'feature_distribution.png': {
    filename: 'feature_distribution.png',
    title: 'Distribuição de Features por Modalidade',
    description: 'Violin plots mostrando a distribuição estatística dos valores das features dentro de cada modalidade.',
    icon: <span className="text-lg">🧪</span>
  },
  'radar_chart.png': {
    filename: 'radar_chart.png',
    title: 'Gráfico Radar das Top Features',
    description: 'Comparação multidimensional das 10 features mais importantes, mostrando importância versus valores normalizados.',
    icon: <span className="text-lg">📡</span>
  }
};

export default function XAIVisualization({ xaiPlots, results }: XAIVisualizationProps) {
  const [selectedPlot, setSelectedPlot] = useState<string | null>(null);
  const [plotError, setPlotError] = useState<string | null>(null);

  if (!xaiPlots || !xaiPlots.plotsGenerated || xaiPlots.plotsGenerated.length === 0) {
    return (
      <div className="bg-white border border-gray-200 rounded-xl p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-4 flex items-center">
          <span className="text-lg mr-2">📊</span>
          Análise XAI Avançada
        </h3>
        <div className="text-center py-8">
          <div className="text-gray-500 mb-2">
            <span className="text-4xl opacity-50">📊</span>
          </div>
          <p className="text-gray-600">Nenhuma visualização XAI foi gerada para esta análise.</p>
        </div>
      </div>
    );
  }

  const handlePlotSelection = (plotName: string) => {
    setSelectedPlot(selectedPlot === plotName ? null : plotName);
    setPlotError(null);
  };

  const getPlotImageSrc = (plotName: string) => {
    // Convert Windows path to URL-friendly format
    const plotPath = xaiPlots.plotsDirectory.replace(/\\/g, '/');
    return `/api/xai-plot?path=${encodeURIComponent(`${plotPath}/${plotName}`)}`;
  };

  return (
    <div className="bg-white border border-gray-200 rounded-xl p-6">
      <h3 className="text-lg font-semibold text-gray-900 mb-6 flex items-center">
        <span className="text-lg mr-2">📊</span>
        Análise XAI Avançada - Explicabilidade da Decisão
      </h3>

      {/* Summary */}
      <div className="mb-6 p-4 bg-blue-50 rounded-lg border border-blue-200">
        <div className="flex items-start">
          <div className="flex-shrink-0">
            <span className="text-blue-600 mt-0.5">🧪</span>
          </div>
          <div className="ml-3">
            <h4 className="text-sm font-medium text-blue-900">
              Análise Completa Gerada
            </h4>
            <p className="text-sm text-blue-700 mt-1">
              {xaiPlots.totalPlots} visualizações foram criadas para explicar como o modelo chegou à conclusão de{' '}
              <strong>{results?.prediction || 'classificação'}</strong> com{' '}
              <strong>{results?.confidence ? (results.confidence * 100).toFixed(1) + '%' : 'N/A'}</strong> de confiança.
            </p>
          </div>
        </div>
      </div>

      {/* Plot Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 mb-6">
        {xaiPlots.plotsGenerated
          .filter(plot => PLOT_DESCRIPTIONS[plot])
          .map((plotName) => {
            const plotInfo = PLOT_DESCRIPTIONS[plotName];
            const isSelected = selectedPlot === plotName;
            
            return (
              <div
                key={plotName}
                className={`cursor-pointer border-2 rounded-lg p-4 transition-all duration-200 hover:shadow-md ${
                  isSelected 
                    ? 'border-blue-500 bg-blue-50' 
                    : 'border-gray-200 bg-white hover:border-gray-300'
                }`}
                onClick={() => handlePlotSelection(plotName)}
              >
                <div className="flex items-center mb-2">
                  <div className={`${isSelected ? 'text-blue-600' : 'text-gray-600'}`}>
                    {plotInfo.icon}
                  </div>
                  <h4 className={`ml-2 font-medium ${isSelected ? 'text-blue-900' : 'text-gray-900'}`}>
                    {plotInfo.title}
                  </h4>
                </div>
                <p className={`text-sm ${isSelected ? 'text-blue-700' : 'text-gray-600'}`}>
                  {plotInfo.description}
                </p>
                {isSelected && (
                  <div className="mt-2 flex items-center text-xs text-blue-600">
                    <div className="w-2 h-2 bg-blue-600 rounded-full mr-2"></div>
                    Clique novamente para fechar
                  </div>
                )}
              </div>
            );
          })}
      </div>

      {/* Selected Plot Display */}
      {selectedPlot && (
        <div className="border border-gray-200 rounded-lg p-4 bg-gray-50">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center">
              <div className="text-blue-600 mr-2">
                {PLOT_DESCRIPTIONS[selectedPlot]?.icon}
              </div>
              <h4 className="text-lg font-semibold text-gray-900">
                {PLOT_DESCRIPTIONS[selectedPlot]?.title}
              </h4>
            </div>
            <button
              onClick={() => setSelectedPlot(null)}
              className="text-gray-500 hover:text-gray-700 text-sm"
            >
              ✕ Fechar
            </button>
          </div>
          
          <p className="text-sm text-gray-600 mb-4">
            {PLOT_DESCRIPTIONS[selectedPlot]?.description}
          </p>

          <div className="relative">
            {plotError ? (
              <div className="text-center py-8">
                <div className="text-red-500 mb-2">⚠️</div>
                <p className="text-red-600 text-sm">
                  Erro ao carregar a visualização: {plotError}
                </p>
                <button 
                  onClick={() => {
                    setPlotError(null);
                    // Force reload
                    window.location.reload();
                  }}
                  className="mt-2 text-xs text-blue-600 hover:text-blue-800"
                >
                  Tentar novamente
                </button>
              </div>
            ) : (
              <div className="w-full overflow-hidden rounded-lg bg-white">
                <img
                  src={getPlotImageSrc(selectedPlot)}
                  alt={PLOT_DESCRIPTIONS[selectedPlot]?.title}
                  className="w-full h-auto"
                  onError={(e) => {
                    console.error('Error loading plot:', e);
                    setPlotError('Falha ao carregar a imagem');
                  }}
                  onLoad={() => setPlotError(null)}
                  style={{ maxHeight: '600px', objectFit: 'contain' }}
                />
              </div>
            )}
          </div>

          {/* Technical Info */}
          <div className="mt-4 p-3 bg-white rounded border text-xs text-gray-500">
            <strong>Arquivo:</strong> {selectedPlot} | 
            <strong className="ml-2">Gerado em:</strong> {new Date().toLocaleString()}
          </div>
        </div>
      )}

      {/* Help Text */}
      <div className="mt-6 text-xs text-gray-500 text-center">
        💡 <strong>Dica:</strong> Clique em qualquer cartão acima para visualizar o gráfico correspondente e entender melhor como o modelo chegou ao diagnóstico.
      </div>
    </div>
  );
}