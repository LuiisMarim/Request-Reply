import React from 'react';
import { ClassificationResult } from '../MainPage';

interface ClassificationResultsProps {
  results: ClassificationResult;
}

export default function ClassificationResults({ results }: ClassificationResultsProps) {
  const getPredictionColor = (prediction: string) => {
    return prediction === 'AUTISTIC' ? 'text-red-600 bg-red-50' : 'text-green-600 bg-green-50';
  };

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return 'text-green-600';
    if (confidence >= 0.6) return 'text-yellow-600';
    return 'text-red-600';
  };

  return (
    <div className="space-y-8">
      {/* Main Result */}
      <div className="text-center p-6 bg-gray-50 rounded-xl">
        <div className={`inline-flex items-center px-6 py-3 rounded-full font-bold text-lg ${getPredictionColor(results.prediction)}`}>
          <div className="w-3 h-3 rounded-full bg-current mr-3"></div>
          {results.prediction === 'AUTISTIC' ? 'TEA DETECTADO' : 'TEA NÃO DETECTADO'}
        </div>
        
        <div className="mt-4">
          <p className="text-sm text-gray-600 mb-2">Nível de Confiança</p>
          <div className={`text-3xl font-bold ${getConfidenceColor(results.confidence)}`}>
            {(results.confidence * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Probability Distribution */}
      <div className="bg-white border border-gray-200 rounded-xl p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Distribuição de Probabilidades</h3>
        
        <div className="space-y-4">
          <div>
            <div className="flex justify-between items-center mb-2">
              <span className="text-sm font-medium text-red-700">TEA (Autistic)</span>
              <span className="text-sm font-semibold text-red-700">
                {(results.probabilities.autistic * 100).toFixed(2)}%
              </span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-3">
              <div 
                className="bg-red-500 h-3 rounded-full transition-all duration-1000"
                style={{ width: `${results.probabilities.autistic * 100}%` }}
              ></div>
            </div>
          </div>
          
          <div>
            <div className="flex justify-between items-center mb-2">
              <span className="text-sm font-medium text-green-700">Não TEA (Non-Autistic)</span>
              <span className="text-sm font-semibold text-green-700">
                {(results.probabilities.nonAutistic * 100).toFixed(2)}%
              </span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-3">
              <div 
                className="bg-green-500 h-3 rounded-full transition-all duration-1000"
                style={{ width: `${results.probabilities.nonAutistic * 100}%` }}
              ></div>
            </div>
          </div>
        </div>
      </div>

      {/* Top Features */}
      <div className="bg-white border border-gray-200 rounded-xl p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Principais Features Identificadas</h3>
        
        <div className="space-y-3">
          {results.topFeatures.slice(0, 8).map((feature, index) => (
            <div key={feature.name} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
              <div className="flex items-center space-x-3">
                <div className="w-6 h-6 bg-blue-500 text-white rounded-full flex items-center justify-center text-xs font-bold">
                  {index + 1}
                </div>
                <span className="font-medium text-gray-900">
                  {feature.name.replace('fused_feature_', 'Feature ')}
                </span>
              </div>
              
              <div className="flex items-center space-x-4">
                <div className="text-right">
                  <div className="text-sm font-semibold text-gray-900">
                    Importância: {(feature.importance * 1000).toFixed(3)}
                  </div>
                  <div className="text-xs text-gray-500">
                    Valor: {feature.value.toFixed(3)}
                  </div>
                </div>
                
                <div className="w-16 bg-gray-200 rounded-full h-2">
                  <div 
                    className="bg-blue-500 h-2 rounded-full"
                    style={{ width: `${(feature.importance * 1000 / Math.max(...results.topFeatures.map(f => f.importance * 1000))) * 100}%` }}
                  ></div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Modality Importance */}
      <div className="bg-white border border-gray-200 rounded-xl p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Importância por Modalidade</h3>
        
        <div className="grid grid-cols-2 gap-4">
          {Object.entries(results.modalityImportance).map(([modality, importance]) => {
            const modalityNames: Record<string, string> = {
              aus: 'Action Units',
              microExpressions: 'Microexpressões', 
              embeddings: 'Embeddings Faciais',
              fuzzy: 'Features Fuzzy'
            };
            
            const modalityColors: Record<string, string> = {
              aus: 'bg-yellow-500',
              microExpressions: 'bg-green-500',
              embeddings: 'bg-blue-500', 
              fuzzy: 'bg-purple-500'
            };
            
            return (
              <div key={modality} className="p-4 bg-gray-50 rounded-lg">
                <div className="flex items-center justify-between mb-2">
                  <span className="font-medium text-gray-900">
                    {modalityNames[modality]}
                  </span>
                  <span className="text-sm font-semibold text-gray-700">
                    {(importance * 1000).toFixed(3)}
                  </span>
                </div>
                
                <div className="w-full bg-gray-200 rounded-full h-2">
                  <div 
                    className={`h-2 rounded-full ${modalityColors[modality]} transition-all duration-1000`}
                    style={{ 
                      width: `${(importance / Math.max(...Object.values(results.modalityImportance))) * 100}%` 
                    }}
                  ></div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Technical Details */}
      <div className="bg-gray-50 border border-gray-200 rounded-xl p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Detalhes Técnicos</h3>
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <span className="font-medium text-gray-700">Modelo:</span>
            <span className="ml-2 text-gray-600">SimpleHybridTEAClassifier</span>
          </div>
          <div>
            <span className="font-medium text-gray-700">Features:</span>
            <span className="ml-2 text-gray-600">1074 dimensões multimodais</span>
          </div>
          <div>
            <span className="font-medium text-gray-700">Algoritmo:</span>
            <span className="ml-2 text-gray-600">Random Forest + Calibração</span>
          </div>
          <div>
            <span className="font-medium text-gray-700">XAI:</span>
            <span className="ml-2 text-gray-600">Feature Importance Analysis</span>
          </div>
        </div>
      </div>
    </div>
  );
}