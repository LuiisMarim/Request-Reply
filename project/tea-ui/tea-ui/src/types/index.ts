// Shared types for TEA Biomarker UI

export interface ClassificationResult {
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
}

export interface ProcessingStep {
  id: string;
  name: string;
  status: 'pending' | 'processing' | 'completed' | 'error';
  duration?: number;
}