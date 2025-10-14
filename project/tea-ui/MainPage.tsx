'use client';

import { useState } from 'react';
import ImageUpload from '@/components/ImageUpload';
import ClassificationResults from '@/components/ClassificationResults';
import ProcessingStatus from '@/components/ProcessingStatus';
import Header from '@/components/Header';

export type ClassificationResult = {
  prediction: 'AUTISTIC' | 'NON_AUTISTIC';
  confidence: number;
  probabilities: {
    autistic: number;
    nonAutistic: number;
  };
  topFeatures: Array<{
    name: string;
    importance: number;
    value: number;
  }>;
  modalityImportance: {
    aus: number;
    microExpressions: number;
    embeddings: number;
    fuzzy: number;
  };
};

export type ProcessingStep = {
  id: string;
  name: string;
  status: 'pending' | 'processing' | 'completed' | 'error';
  duration?: number;
};

export default function Home() {
  const [uploadedImage, setUploadedImage] = useState<File | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingSteps, setProcessingSteps] = useState<ProcessingStep[]>([]);
  const [results, setResults] = useState<ClassificationResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleImageUpload = async (file: File) => {
    setUploadedImage(file);
    setError(null);
    setResults(null);
    
    // Initialize processing steps
    const steps: ProcessingStep[] = [
      { id: '1', name: 'Validação da Imagem', status: 'pending' },
      { id: '2', name: 'Extração de Features', status: 'pending' },
      { id: '3', name: 'Classificação', status: 'pending' },
      { id: '4', name: 'Análise XAI', status: 'pending' },
    ];
    
    setProcessingSteps(steps);
    setIsProcessing(true);
    
    try {
      await processImage(file, steps);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro no processamento');
      setIsProcessing(false);
    }
  };

  const processImage = async (file: File, steps: ProcessingStep[]) => {
    const formData = new FormData();
    formData.append('image', file);

    for (let i = 0; i < steps.length; i++) {
      // Update current step to processing
      const updatedSteps = [...steps];
      updatedSteps[i].status = 'processing';
      setProcessingSteps(updatedSteps);

      try {
        const response = await fetch(`/api/process-step/${i + 1}`, {
          method: 'POST',
          body: formData,
        });

        if (!response.ok) {
          throw new Error(`Erro na etapa ${i + 1}`);
        }

        const stepResult = await response.json();
        
        // Update step to completed
        updatedSteps[i].status = 'completed';
        updatedSteps[i].duration = stepResult.duration;
        setProcessingSteps(updatedSteps);
        
        // If this is the final step, set results
        if (i === steps.length - 1) {
          setResults(stepResult.results);
          setIsProcessing(false);
        }
        
        // Add delay for better UX
        await new Promise(resolve => setTimeout(resolve, 500));
        
      } catch (err) {
        updatedSteps[i].status = 'error';
        setProcessingSteps(updatedSteps);
        throw err;
      }
    }
  };

  const handleReset = () => {
    setUploadedImage(null);
    setIsProcessing(false);
    setProcessingSteps([]);
    setResults(null);
    setError(null);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100">
      <Header />
      
      <main className="container mx-auto px-4 py-8">
        <div className="max-w-4xl mx-auto space-y-8">
          
          {/* Upload Section */}
          <div className="bg-white rounded-2xl shadow-lg border border-gray-200 overflow-hidden">
            <div className="p-8">
              <h2 className="text-2xl font-bold text-gray-900 mb-6 text-center">
                Upload de Imagem para Classificação
              </h2>
              <ImageUpload 
                onImageUpload={handleImageUpload}
                disabled={isProcessing}
                uploadedImage={uploadedImage}
              />
            </div>
          </div>

          {/* Processing Status */}
          {processingSteps.length > 0 && (
            <div className="bg-white rounded-2xl shadow-lg border border-gray-200 overflow-hidden">
              <div className="p-8">
                <h2 className="text-2xl font-bold text-gray-900 mb-6">
                  Status do Processamento
                </h2>
                <ProcessingStatus 
                  steps={processingSteps}
                  isProcessing={isProcessing}
                />
              </div>
            </div>
          )}

          {/* Error Display */}
          {error && (
            <div className="bg-white rounded-2xl shadow-lg border border-red-200 overflow-hidden">
              <div className="p-8">
                <div className="flex items-center space-x-3">
                  <div className="flex-shrink-0">
                    <div className="w-8 h-8 bg-red-100 rounded-full flex items-center justify-center">
                      <svg className="w-4 h-4 text-red-600" fill="currentColor" viewBox="0 0 20 20">
                        <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clipRule="evenodd" />
                      </svg>
                    </div>
                  </div>
                  <div>
                    <h3 className="text-lg font-medium text-red-800">Erro no Processamento</h3>
                    <p className="text-red-600">{error}</p>
                  </div>
                </div>
                <button
                  onClick={handleReset}
                  className="mt-4 px-4 py-2 bg-red-600 text-white rounded-lg hover:bg-red-700 transition-colors"
                >
                  Tentar Novamente
                </button>
              </div>
            </div>
          )}

          {/* Results Section */}
          {results && (
            <div className="bg-white rounded-2xl shadow-lg border border-gray-200 overflow-hidden">
              <div className="p-8">
                <div className="flex items-center justify-between mb-6">
                  <h2 className="text-2xl font-bold text-gray-900">
                    Resultados da Classificação
                  </h2>
                  <button
                    onClick={handleReset}
                    className="px-4 py-2 bg-gray-600 text-white rounded-lg hover:bg-gray-700 transition-colors"
                  >
                    Nova Classificação
                  </button>
                </div>
                <ClassificationResults results={results} />
              </div>
            </div>
          )}
          
        </div>
      </main>
    </div>
  );
}