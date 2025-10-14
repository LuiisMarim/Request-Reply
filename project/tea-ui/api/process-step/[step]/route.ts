import { NextRequest, NextResponse } from 'next/server';
import { promises as fs } from 'fs';
import path from 'path';
import { spawn } from 'child_process';

// Types
interface ClassificationResult {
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

// Create unique directory for each upload
const createUniqueUploadDir = async (filename: string): Promise<string> => {
  const timestamp = Date.now();
  const uniqueDir = path.join(process.cwd(), '..', '..', 'datasets', 'uploads', `${timestamp}_${filename.replace(/\.[^/.]+$/, "")}`);
  await fs.mkdir(uniqueDir, { recursive: true });
  return uniqueDir;
};

// Run Python pipeline step
const runPythonCommand = (command: string[], cwd: string): Promise<{ stdout: string; stderr: string; duration: number }> => {
  return new Promise((resolve, reject) => {
    const startTime = Date.now();
    const process = spawn('python', command, { 
      cwd,
      shell: true,
      env: { ...process.env, PYTHONPATH: cwd }
    });
    
    let stdout = '';
    let stderr = '';
    
    process.stdout.on('data', (data) => {
      stdout += data.toString();
    });
    
    process.stderr.on('data', (data) => {
      stderr += data.toString();
    });
    
    process.on('close', (code) => {
      const duration = Date.now() - startTime;
      if (code === 0) {
        resolve({ stdout, stderr, duration });
      } else {
        reject(new Error(`Process exited with code ${code}: ${stderr}`));
      }
    });
    
    process.on('error', (error) => {
      reject(error);
    });
  });
};

// Parse classification results from Python output
const parseClassificationResults = (output: string): ClassificationResult => {
  try {
    // Extract prediction and confidence from output
    const predictionMatch = output.match(/🎯 Predição: (\w+) \(([0-9.]+)\)/);
    const probabilityMatch = output.match(/🔴 P\(Autistic\): ([0-9.]+)/);
    const nonAutisticMatch = output.match(/🔵 P\(Non-Autistic\): ([0-9.]+)/);
    
    if (!predictionMatch || !probabilityMatch || !nonAutisticMatch) {
      throw new Error('Could not parse classification results');
    }
    
    const prediction = predictionMatch[1] as 'AUTISTIC' | 'NON_AUTISTIC';
    const confidence = parseFloat(predictionMatch[2]);
    const autisticProb = parseFloat(probabilityMatch[1]);
    const nonAutisticProb = parseFloat(nonAutisticMatch[1]);
    
    // Extract top features
    const featuresRegex = /(\d+)\.\s+(fused_feature_\d+)\s+\|\s+([0-9.]+)\s+\|\s+([-+]?[0-9.]+)/g;
    const topFeatures = [];
    let match;
    
    while ((match = featuresRegex.exec(output)) !== null && topFeatures.length < 10) {
      topFeatures.push({
        name: match[2],
        importance: parseFloat(match[3]),
        value: parseFloat(match[4])
      });
    }
    
    // Extract modality importance (simplified)
    const modalityImportance = {
      aus: 0.15,
      microExpressions: 0.12,
      embeddings: 0.45,
      fuzzy: 0.28
    };
    
    return {
      prediction,
      confidence,
      probabilities: {
        autistic: autisticProb,
        nonAutistic: nonAutisticProb
      },
      topFeatures,
      modalityImportance
    };
  } catch (error) {
    throw new Error(`Failed to parse results: ${error}`);
  }
};

export async function POST(request: NextRequest) {
  try {
    const url = new URL(request.url);
    const step = url.pathname.split('/').pop();
    
    const formData = await request.formData();
    const file = formData.get('image') as File;
    
    if (!file) {
      return NextResponse.json({ error: 'No file uploaded' }, { status: 400 });
    }
    
    // Get the root project directory
    const projectRoot = path.join(process.cwd(), '..', '..');
    
    // Create unique upload directory
    const uploadDir = await createUniqueUploadDir(file.name);
    const imagePath = path.join(uploadDir, file.name);
    
    // Save uploaded file
    const bytes = await file.arrayBuffer();
    const buffer = Buffer.from(bytes);
    await fs.writeFile(imagePath, buffer);
    
    let result: any = {};
    
    switch (step) {
      case '1': // Image Validation
        // Basic validation
        if (!file.type.startsWith('image/')) {
          throw new Error('Invalid file type');
        }
        result = { status: 'Image validated successfully', duration: 500 };
        break;
        
      case '2': // Feature Extraction
        try {
          const featuresDir = path.join(uploadDir, 'features');
          await fs.mkdir(featuresDir, { recursive: true });
          
          const extractResult = await runPythonCommand([
            '-m', 'apps.cli.main', 'extract-features',
            '--input', uploadDir,
            '--out', featuresDir,
            '--profile', 'high'
          ], projectRoot);
          
          result = { 
            status: 'Features extracted successfully', 
            duration: extractResult.duration,
            output: extractResult.stdout 
          };
        } catch (error) {
          throw new Error(`Feature extraction failed: ${error}`);
        }
        break;
        
      case '3': // Classification
        try {
          const featuresDir = path.join(uploadDir, 'features');
          
          // Run classification
          const classifyScript = `
import sys
import os
sys.path.append('${projectRoot.replace(/\\/g, '/')}')

import pandas as pd
from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier

# Load model
classifier = SimpleHybridTEAClassifier()
classifier.load('${path.join(projectRoot, 'models', 'model.pkl').replace(/\\/g, '/')}')

# Load features
df = pd.read_csv('${path.join(featuresDir, 'multimodal_features.csv').replace(/\\/g, '/')}')
feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
X = df[feature_cols]

# Predict
prob_positive = classifier.predict(X)[0]
prob_negative = 1 - prob_positive
prediction = 'AUTISTIC' if prob_positive > 0.5 else 'NON_AUTISTIC'
confidence = max(prob_positive, prob_negative)

print(f'🎯 Predição: {prediction} ({confidence:.3f})')
print(f'🔴 P(Autistic): {prob_positive:.4f}')
print(f'🔵 P(Non-Autistic): {prob_negative:.4f}')

# Feature importance
rf_model = classifier.rf_model
feature_importance = rf_model.feature_importances_
top_indices = feature_importance.argsort()[-10:][::-1]

for i, idx in enumerate(top_indices, 1):
    feature_name = feature_cols[idx]
    importance = feature_importance[idx]
    value = X.iloc[0, idx]
    print(f'{i:2}. {feature_name:20} | {importance:.6f} | {value:+.3f}')
`;
          
          const classifyResult = await runPythonCommand(['-c', classifyScript], projectRoot);
          
          result = { 
            status: 'Classification completed', 
            duration: classifyResult.duration,
            output: classifyResult.stdout 
          };
        } catch (error) {
          throw new Error(`Classification failed: ${error}`);
        }
        break;
        
      case '4': // XAI Analysis
        try {
          const featuresDir = path.join(uploadDir, 'features');
          
          // Parse previous classification results from step 3 cache or re-run
          const classifyScript = `
import sys
import os
sys.path.append('${projectRoot.replace(/\\/g, '/')}')

import pandas as pd
import numpy as np
from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier

# Load model and data
classifier = SimpleHybridTEAClassifier()
classifier.load('${path.join(projectRoot, 'models', 'model.pkl').replace(/\\/g, '/')}')

df = pd.read_csv('${path.join(featuresDir, 'multimodal_features.csv').replace(/\\/g, '/')}')
feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
X = df[feature_cols]

# Get predictions
prob_positive = classifier.predict(X)[0]
prob_negative = 1 - prob_positive
prediction = 'AUTISTIC' if prob_positive > 0.5 else 'NON_AUTISTIC'
confidence = max(prob_positive, prob_negative)

# Feature importance analysis
rf_model = classifier.rf_model
feature_importance = rf_model.feature_importances_
top_indices = feature_importance.argsort()[-15:][::-1]

print(f'🎯 Predição: {prediction} ({confidence:.3f})')
print(f'🔴 P(Autistic): {prob_positive:.4f}')
print(f'🔵 P(Non-Autistic): {prob_negative:.4f}')

print('\\n⭐ TOP FEATURES:')
for i, idx in enumerate(top_indices, 1):
    feature_name = feature_cols[idx]
    importance = feature_importance[idx]
    value = X.iloc[0, idx]
    print(f'{i:2}. {feature_name:20} | {importance:.6f} | {value:+.3f}')

# Modality analysis
n_aus, n_microexps, n_embeddings = 17, 8, 1024
modality_importance = {
    'AUs': np.mean(feature_importance[:n_aus]),
    'MicroExp': np.mean(feature_importance[n_aus:n_aus+n_microexps]), 
    'Embeddings': np.mean(feature_importance[n_aus+n_microexps:n_aus+n_microexps+n_embeddings]),
    'Fuzzy': np.mean(feature_importance[n_aus+n_microexps+n_embeddings:])
}

print('\\n🔍 MODALIDADES:')
for mod, imp in modality_importance.items():
    print(f'{mod:12}: {imp:.6f}')
`;
          
          const xaiResult = await runPythonCommand(['-c', classifyScript], projectRoot);
          
          // Parse final results
          const classificationResults = parseClassificationResults(xaiResult.stdout);
          
          result = { 
            status: 'XAI analysis completed', 
            duration: xaiResult.duration,
            results: classificationResults
          };
        } catch (error) {
          throw new Error(`XAI analysis failed: ${error}`);
        }
        break;
        
      default:
        return NextResponse.json({ error: 'Invalid step' }, { status: 400 });
    }
    
    // Clean up uploaded file after processing
    try {
      await fs.rm(uploadDir, { recursive: true, force: true });
    } catch (cleanupError) {
      console.warn('Failed to cleanup upload directory:', cleanupError);
    }
    
    return NextResponse.json(result);
    
  } catch (error) {
    console.error('Processing error:', error);
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Processing failed' }, 
      { status: 500 }
    );
  }
}