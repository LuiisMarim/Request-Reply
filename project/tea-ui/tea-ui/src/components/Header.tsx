import React from 'react';

export default function Header() {
  return (
    <header className="bg-white shadow-sm border-b border-gray-200">
      <div className="container mx-auto px-4 py-6">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-4">
            <div className="w-12 h-12 bg-black rounded-lg flex items-center justify-center">
              <span className="text-white font-bold text-lg">TEA</span>
            </div>
            <div>
              <h1 className="text-2xl font-bold text-gray-900">
                TEA Biomarker Classifier
              </h1>
              <p className="text-sm text-gray-600">
                Sistema de classificação automática para Transtorno do Espectro Autista
              </p>
            </div>
          </div>
          
          <div className="flex items-center space-x-4">
            <div className="text-right">
              <div className="text-sm font-medium text-gray-900">
                Versão 1.0.0
              </div>
              <div className="text-xs text-gray-500">
                Multimodal AI Pipeline
              </div>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}