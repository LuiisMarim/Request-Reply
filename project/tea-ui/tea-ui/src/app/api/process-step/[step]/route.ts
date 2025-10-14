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
const runPythonCommand = (command: string[], cwd: string, pythonPath: string = 'python'): Promise<{ stdout: string; stderr: string; duration: number }> => {
  return new Promise((resolve, reject) => {
    console.log(`Running Python command: ${pythonPath} ${command.join(' ')}`);
    console.log(`Working directory: ${cwd}`);
    
    const startTime = Date.now();
    const childProcess = spawn(pythonPath, command, { 
      cwd,
      shell: true,
      env: { 
        ...process.env, 
        PYTHONPATH: cwd,
        PYTHONIOENCODING: 'utf-8',
        PYTHONUTF8: '1'
      }
    });
    
    let stdout = '';
    let stderr = '';
    
    childProcess.stdout?.on('data', (data: Buffer) => {
      const output = data.toString();
      stdout += output;
      console.log('Python stdout:', output);
    });
    
    childProcess.stderr?.on('data', (data: Buffer) => {
      const error = data.toString();
      stderr += error;
      console.error('Python stderr:', error);
    });
    
    childProcess.on('close', (code: number | null) => {
      const duration = Date.now() - startTime;
      console.log(`Python process finished with code ${code} in ${duration}ms`);
      
      if (code === 0) {
        resolve({ stdout, stderr, duration });
      } else {
        const errorMsg = `Python process failed with exit code ${code}.\nStderr: ${stderr}\nStdout: ${stdout}`;
        console.error(errorMsg);
        reject(new Error(errorMsg));
      }
    });
    
    childProcess.on('error', (error: Error) => {
      console.error('Python process error:', error);
      reject(new Error(`Failed to start Python process: ${error.message}`));
    });
  });
};

// Parse classification results from Python output
const parseClassificationResults = (output: string): ClassificationResult => {
  try {
    // Look for Results: {'prediction': 0, 'confidence': 0.73, ...} format
    const resultsMatch = output.match(/Results: (\{[^}]+\})/);
    
    if (resultsMatch) {
      // Parse the Python dictionary format
      const resultsStr = resultsMatch[1];
      
      // Extract values using regex
      const predictionMatch = resultsStr.match(/'prediction': (\d+)/);
      const confidenceMatch = resultsStr.match(/'confidence': ([0-9.]+)/);
      const teaProbMatch = resultsStr.match(/'tea': ([0-9.]+)/);
      const nonTeaProbMatch = resultsStr.match(/'non_tea': ([0-9.]+)/);
      
      if (predictionMatch && confidenceMatch && teaProbMatch && nonTeaProbMatch) {
        const predictionValue = parseInt(predictionMatch[1]);
        const confidence = parseFloat(confidenceMatch[1]);
        const teaProb = parseFloat(teaProbMatch[1]);
        const nonTeaProb = parseFloat(nonTeaProbMatch[1]);
        
        return {
          prediction: teaProb > nonTeaProb ? 'AUTISTIC' : 'NON_AUTISTIC',
          confidence,
          probabilities: {
            autistic: teaProb,
            nonAutistic: nonTeaProb
          },
          topFeatures: [], // Will be populated by XAI step
          modalityImportance: {
            aus: 0.15,
            microExpressions: 0.12,
            embeddings: 0.45,
            fuzzy: 0.28
          }
        };
      }
    }
    
    // Fallback: try legacy format
    const predictionMatch = output.match(/🎯 Predição: (\w+) \(([0-9.]+)\)/);
    const probabilityMatch = output.match(/🔴 P\(Autistic\): ([0-9.]+)/);
    const nonAutisticMatch = output.match(/🔵 P\(Non-Autistic\): ([0-9.]+)/);
    
    if (predictionMatch && probabilityMatch && nonAutisticMatch) {
      const prediction = predictionMatch[1] as 'AUTISTIC' | 'NON_AUTISTIC';
      const confidence = parseFloat(predictionMatch[2]);
      const autisticProb = parseFloat(probabilityMatch[1]);
      const nonAutisticProb = parseFloat(nonAutisticMatch[1]);
      
      return {
        prediction,
        confidence,
        probabilities: {
          autistic: autisticProb,
          nonAutistic: nonAutisticProb
        },
        topFeatures: [],
        modalityImportance: {
          aus: 0.15,
          microExpressions: 0.12,
          embeddings: 0.45,
          fuzzy: 0.28
        }
      };
    }
    
    throw new Error('Could not parse classification results from output');
  } catch (error) {
    console.error('Parse error details:', error);
    console.error('Output to parse:', output);
    throw new Error(`Failed to parse results: ${error}`);
  }
};

export async function POST(request: NextRequest) {
  try {
    const url = new URL(request.url);
    const step = url.pathname.split('/').pop();
    
    const formData = await request.formData();
    const file = formData.get('image') as File;
    const existingUploadId = formData.get('uploadId') as string;
    
    console.log(`\n⭐ ========== INCOMING REQUEST: STEP ${step} ==========`);
    console.log(`⭐ STEP ${step}: File name = ${file?.name}`);
    console.log(`⭐ STEP ${step}: Existing uploadId = ${existingUploadId}`);
    console.log(`⭐ STEP ${step}: File size = ${file?.size} bytes`);
    console.log(`⭐ ==============================================`);
    
    if (!file) {
      return NextResponse.json({ error: 'No file uploaded' }, { status: 400 });
    }
    
    // Get the root project directory
    const projectRoot = path.join(process.cwd(), '..', '..');
    
    // Use existing upload directory if provided, otherwise create new one
    let uploadDir: string;
    if (existingUploadId && step !== '1') {
      // For steps 2, 3, 4 - reuse existing directory
      uploadDir = path.join(projectRoot, 'datasets', 'uploads', existingUploadId);
    } else {
      // For step 1 - create new directory
      uploadDir = await createUniqueUploadDir(file.name);
    }
    const imagePath = path.join(uploadDir, file.name);
    
    // Save uploaded file (ensure directory exists first)
    await fs.mkdir(uploadDir, { recursive: true });
    const bytes = await file.arrayBuffer();
    const buffer = Buffer.from(bytes);
    await fs.writeFile(imagePath, buffer);
    
    let result: { status: string; duration: number; output?: string; results?: ClassificationResult; uploadId?: string; xaiPlots?: any } = { status: '', duration: 0 };
    
    switch (step) {
      case '1': // Image Validation
        // Basic validation
        if (!file.type.startsWith('image/')) {
          throw new Error('Invalid file type');
        }
        // Extract uploadId from path for subsequent steps
        const uploadId = path.basename(uploadDir);
        result = { status: 'Image validated successfully', duration: 500, uploadId };
        break;
        
      case '2': // Feature Extraction
        try {
          console.log('\n\n🟡 ==================== STEP 2: FEATURE EXTRACTION ====================');
          console.log('🟡 STEP 2: Starting feature extraction process...');
          console.log(`🟡 STEP 2: uploadId = ${existingUploadId}`);
          console.log(`🟡 STEP 2: File name = ${file.name}`);
          console.log(`🟡 STEP 2: Upload directory = ${uploadDir}`);
          console.log(`🟡 STEP 2: Image path = ${imagePath}`);
          
          const featuresDir = path.join(uploadDir, 'features');
          await fs.mkdir(featuresDir, { recursive: true });
          console.log(`✓ Features directory created: ${featuresDir}`);
          
          console.log(`Extracting features for: ${imagePath}`);
          console.log(`Output directory: ${featuresDir}`);
          console.log(`Project root: ${projectRoot}`);
          
          // Check if input file exists
          try {
            await fs.access(imagePath);
            const stats = await fs.stat(imagePath);
            console.log(`✓ Input file exists: ${imagePath} (${stats.size} bytes)`);
          } catch (error) {
            console.error(`✗ Input file does not exist: ${imagePath}`);
            throw new Error(`Input file not found: ${imagePath}`);
          }
          
          // Use the virtual environment Python
          const venvPythonPath = path.join(projectRoot, '.venv', 'Scripts', 'python.exe');
          console.log(`Python executable: ${venvPythonPath}`);
          
          // First check if the Python environment is available
          const pythonCheckResult = await runPythonCommand([
            '--version'
          ], projectRoot, venvPythonPath);
          
          console.log(`Python version: ${pythonCheckResult.stdout}`);
          
          // Use the official CLI pipeline instead of direct extractor
          
          console.log('🟡 STEP 2: Executing CLI feature extraction...');
          const extractResult = await runPythonCommand([
            '-m', 'apps.cli.main', 'extract-features',
            '--input', `"${uploadDir}"`,
            '--out', `"${featuresDir}"`, 
            '--profile', 'high'
          ], projectRoot, venvPythonPath);
          
          console.log('🟡 STEP 2: Python script execution completed');
          console.log('🟡 STEP 2: Script stdout:', extractResult.stdout);
          console.log('🟡 STEP 2: Script stderr:', extractResult.stderr);
          console.log('🟡 STEP 2: Script duration:', extractResult.duration);
          
          // CLI execution completed
          
          // Check if features file was created
          const featuresFile = path.join(featuresDir, 'multimodal_features.csv');
          console.log(`Checking for features file: ${featuresFile}`);
          try {
            await fs.access(featuresFile);
            const stats = await fs.stat(featuresFile);
            console.log(`✓ Features file created: ${featuresFile} (${stats.size} bytes)`);
            
            // List directory contents for debugging
            const dirContents = await fs.readdir(featuresDir);
            console.log(`Features directory contents: ${dirContents.join(', ')}`);
            
          } catch (error) {
            console.error(`✗ Features file not created at ${featuresFile}`);
            console.error('Access error:', error);
            
            // Check if directory exists
            try {
              const dirContents = await fs.readdir(featuresDir);
              console.log(`Features directory exists but empty. Contents: ${dirContents.join(', ')}`);
            } catch (dirError) {
              console.error(`Features directory does not exist: ${dirError}`);
            }
            
            throw new Error(`Features file not created at ${featuresFile}`);
          }
          
          // CRITICAL FIX: Add delay and final verification to prevent race condition
          console.log('🟡 STEP 2: Adding safety delay to prevent race condition...');
          await new Promise(resolve => setTimeout(resolve, 2000)); // 2 second delay
          
          // Final verification after delay
          try {
            await fs.access(featuresFile);
            const finalStats = await fs.stat(featuresFile);
            console.log(`🟢 STEP 2: FINAL VERIFICATION PASSED - Features file still exists: ${featuresFile} (${finalStats.size} bytes)`);
          } catch (finalError) {
            console.error(`🚨 STEP 2: CRITICAL ERROR - Features file disappeared after delay: ${featuresFile}`);
            throw new Error(`Features file disappeared after creation: ${finalError}`);
          }

          // 🚀 RACE CONDITION FIX: Execute classification immediately after feature extraction
          console.log('🚀 STEP 2: Executing classification immediately to prevent race condition...');
          
          const classifyScript = `
import sys
import os
sys.path.append('${projectRoot.replace(/\\/g, '/')}')

try:
    import pandas as pd
    from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier

    print("Loading model...")
    classifier = SimpleHybridTEAClassifier()
    classifier.load('${path.join(projectRoot, 'models', 'model.pkl').replace(/\\/g, '/')}')

    print("Loading features...")
    features_file = '${path.join(featuresDir, 'multimodal_features.csv').replace(/\\/g, '/')}'
    
    print(f"Reading features from: {features_file}")
    df = pd.read_csv(features_file)
    
    # Get feature columns (exclude metadata)
    feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
    features = df[feature_cols].values
    
    print(f"Features shape: {features.shape}")
    
    # DEBUG: Show some feature values to verify they're different for each image
    print(f"First 10 features: {features[0][:10]}")
    print(f"Last 10 features: {features[0][-10:]}")
    print(f"Features min: {features[0].min():.6f}, max: {features[0].max():.6f}, mean: {features[0].mean():.6f}")
    
    # Predict
    predictions = classifier.predict(features)
    probabilities = classifier.predict_proba(features)
    
    print(f"Prediction: {predictions[0]}")
    print(f"Probabilities: {probabilities[0]}")
    
    # DEBUG: Verify model is actually working
    print(f"Model classes: {classifier.rf_model.classes_ if hasattr(classifier, 'rf_model') else 'No rf_model found'}")
    
    # Save results 
    results = {
        'prediction': int(predictions[0]),
        'confidence': float(probabilities[0].max()),
        'probabilities': {
            'non_tea': float(probabilities[0][0]),
            'tea': float(probabilities[0][1])
        },
        'features_used': len(feature_cols)
    }
    
    import json
    with open('${path.join(uploadDir, 'classification_results.json').replace(/\\/g, '/')}', 'w') as f:
        json.dump(results, f, indent=2)
        
    print("SUCCESS: Classification completed")
    print(f"Results: {results}")
    
except Exception as e:
    print(f"ERROR: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
`;

          // Write and execute classification script
          const classifyPath = path.join(uploadDir, 'classify_immediate.py');
          await fs.writeFile(classifyPath, classifyScript, 'utf8');
          
          const classifyResult = await runPythonCommand([
            `"${classifyPath}"`
          ], projectRoot, venvPythonPath);
          
          console.log('🟢 STEP 2: Immediate classification completed');
          console.log('🟢 STEP 2: Classification output:', classifyResult.stdout);
          
          // Clean up classification script
          try {
            await fs.unlink(classifyPath);
          } catch (error) {
            console.warn('Failed to delete classification script:', error);
          }

          // Extract classification results from stdout
          const classificationResults = parseClassificationResults(classifyResult.stdout);
          
          console.log('🟢 STEP 2: Feature Extraction + Classification completed successfully!');
          result = { 
            status: 'Features extracted and classified successfully', 
            duration: extractResult.duration + classifyResult.duration,
            output: `${extractResult.stdout}\n--- CLASSIFICATION ---\n${classifyResult.stdout}`,
            results: classificationResults
          };
        } catch (error) {
          console.error('🔴 ==================== STEP 2 ERROR ====================');
          console.error('🔴 STEP 2: Feature extraction error:', error);
          console.error('🔴 STEP 2: Error details:', error instanceof Error ? error.message : String(error));
          console.error('🔴 STEP 2: Error stack:', error instanceof Error ? error.stack : 'No stack trace');
          console.error('🔴 ============================================');
          throw new Error(`Feature extraction failed: ${error instanceof Error ? error.message : String(error)}`);
        }
        break;
        
      case '3': // Classification
        try {
          const featuresDir = path.join(uploadDir, 'features');
          
          // 🚨 CRITICAL PRE-CHECK: Verify features exist BEFORE starting classification
          console.log('🔴 STEP 3: CRITICAL PRE-CHECK - Verifying features exist before classification...');
          const expectedFeaturesFile = path.join(featuresDir, 'multimodal_features.csv');
          
          try {
            await fs.access(expectedFeaturesFile);
            const preStats = await fs.stat(expectedFeaturesFile);
            console.log(`🟢 STEP 3: PRE-CHECK PASSED - Features file exists: ${expectedFeaturesFile} (${preStats.size} bytes)`);
            
            // List directory contents
            const preContents = await fs.readdir(featuresDir);
            console.log(`🟢 STEP 3: Features directory contents: ${preContents.join(', ')}`);
          } catch (preError) {
            console.error(`🚨 STEP 3: PRE-CHECK FAILED - Features file missing: ${expectedFeaturesFile}`);
            console.error(`🚨 STEP 3: Pre-check error:`, preError);
            
            // Check if directory exists at all
            try {
              const dirExists = await fs.access(featuresDir);
              console.log(`🚨 STEP 3: Features directory exists but file is missing`);
              const dirContents = await fs.readdir(featuresDir);
              console.log(`🚨 STEP 3: Directory contents: ${dirContents.join(', ')}`);
            } catch (dirError) {
              console.error(`🚨 STEP 3: Features directory does not exist: ${dirError}`);
            }
            
            throw new Error(`Features file missing at classification start: ${expectedFeaturesFile}`);
          }
          
          // Create classification script file
          const classifyScript = `
import sys
import os
sys.path.append('${projectRoot.replace(/\\/g, '/')}')

try:
    import pandas as pd
    from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier

    print("Loading model...")
    # Load model
    classifier = SimpleHybridTEAClassifier()
    classifier.load('${path.join(projectRoot, 'models', 'model.pkl').replace(/\\/g, '/')}')

    print("Loading features...")
    
    import time
    import os
    features_file = '${path.join(featuresDir, 'multimodal_features.csv').replace(/\\/g, '/')}'
    
    print(f"Looking for features file: {features_file}")
    
    # Wait for file to be available (up to 15 seconds with smaller intervals) - UPDATED
    max_wait = 30  # 30 attempts
    wait_time = 0
    while not os.path.exists(features_file) and wait_time < max_wait:
        print(f"Waiting for features file... attempt {wait_time+1}/{max_wait}")
        
        # Check directory contents for debugging
        dir_path = os.path.dirname(features_file)
        if os.path.exists(dir_path):
            contents = os.listdir(dir_path)
            print(f"Directory {dir_path} contents: {contents}")
        else:
            print(f"Directory {dir_path} does not exist")
            
        time.sleep(0.5)
        wait_time += 1
    
    if not os.path.exists(features_file):
        print(f"ERROR: Features file not found after {max_wait * 0.5} seconds: {features_file}")
        # Final directory check
        dir_path = os.path.dirname(features_file)
        if os.path.exists(dir_path):
            print(f"Final directory contents: {os.listdir(dir_path)}")
        sys.exit(1)
        
    print(f"Features file found: {features_file}")
    # Load features
    df = pd.read_csv(features_file)
    feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
    X = df[feature_cols]

    print("Running classification...")
    # Predict
    prob_positive = classifier.predict(X)[0]
    prob_negative = 1 - prob_positive
    prediction = 'AUTISTIC' if prob_positive > 0.5 else 'NON_AUTISTIC'
    confidence = max(prob_positive, prob_negative)

    print(f'Predicao: {prediction} ({confidence:.3f})')
    print(f'P(Autistic): {prob_positive:.4f}')
    print(f'P(Non-Autistic): {prob_negative:.4f}')

    # Feature importance
    rf_model = classifier.rf_model
    feature_importance = rf_model.feature_importances_
    top_indices = feature_importance.argsort()[-10:][::-1]

    print("Top 10 most important features:")
    for i, idx in enumerate(top_indices, 1):
        feature_name = feature_cols[idx]
        importance = feature_importance[idx]
        value = X.iloc[0, idx]
        print(f'{i:2}. {feature_name:20} | {importance:.6f} | {value:+.3f}')
        
    print("Classification completed successfully")

except Exception as e:
    print(f"ERROR: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
`;

          // Write script to temporary file
          const classifyScriptPath = path.join(uploadDir, 'classify.py');
          await fs.writeFile(classifyScriptPath, classifyScript, 'utf8');

          const venvPythonPath = path.join(projectRoot, '.venv', 'Scripts', 'python.exe');
          const classifyResult = await runPythonCommand([classifyScriptPath], projectRoot, venvPythonPath);
          
          // Clean up temp script
          try {
            await fs.unlink(classifyScriptPath);
          } catch (error) {
            console.warn('Failed to delete classify script:', error);
          }
          
          result = { 
            status: 'Classification completed', 
            duration: classifyResult.duration,
            output: classifyResult.stdout 
          };
        } catch (error) {
          throw new Error(`Classification failed: ${error}`);
        }
        break;      case '4': // Enhanced XAI Analysis with Visualizations
        try {
          const featuresDir = path.join(uploadDir, 'features');
          
          // Use the virtual environment Python
          const venvPythonPath = path.join(projectRoot, '.venv', 'Scripts', 'python.exe');
          console.log(`🔍 STEP 4: Python executable: ${venvPythonPath}`);
          
          // Enhanced XAI analysis script with visualizations
          const classifyScript = `
import sys
import os
sys.path.append('${projectRoot.replace(/\\/g, '/')}')

try:
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    import json
    from infrastructure.models.simple_hybrid_classifier import SimpleHybridTEAClassifier
    from math import pi

    # Set style for better plots
    try:
        plt.style.use('seaborn-v0_8')
    except OSError:
        plt.style.use('seaborn')
    sns.set_palette("husl")

    # Load model and features
    classifier = SimpleHybridTEAClassifier()
    classifier.load('${path.join(projectRoot, 'models', 'model.pkl').replace(/\\/g, '/')}')
    
    features_file = '${path.join(featuresDir, 'multimodal_features.csv').replace(/\\/g, '/')}'
    df = pd.read_csv(features_file)
    
    feature_cols = [col for col in df.columns if col.startswith('fused_feature_')]
    X = df[feature_cols]
    
    # Make prediction
    prob_positive = classifier.predict(X)[0]
    prob_negative = 1 - prob_positive
    prediction = 'AUTISTIC' if prob_positive > 0.5 else 'NON_AUTISTIC'
    confidence = max(prob_positive, prob_negative)

    print(f'🎯 Predição: {prediction} ({confidence:.3f})')
    print(f'🔴 P(Autistic): {prob_positive:.4f}')
    print(f'🔵 P(Non-Autistic): {prob_negative:.4f}')

    # Feature importance analysis  
    rf_model = classifier.rf_model
    feature_importance = rf_model.feature_importances_
    top_indices = np.argsort(feature_importance)[-15:][::-1]

    print('\\n⭐ TOP FEATURES:')
    for i, idx in enumerate(top_indices, 1):
        feature_name = feature_cols[idx]
        importance = feature_importance[idx]
        value = X.iloc[0, idx]
        print(f'{i:2}. {feature_name:20} | {importance:.6f} | {value:+.3f}')

    # Modality analysis
    n_aus, n_microexps, n_embeddings = 17, 8, 1024
    n_fuzzy = len(feature_cols) - n_aus - n_microexps - n_embeddings
    
    modality_ranges = {
        'Action Units': (0, n_aus),
        'Microexpressions': (n_aus, n_aus + n_microexps),
        'Embeddings': (n_aus + n_microexps, n_aus + n_microexps + n_embeddings),
        'Fuzzy Features': (n_aus + n_microexps + n_embeddings, len(feature_cols))
    }
    
    modality_importance = {}
    modality_values = {}
    
    for mod, (start, end) in modality_ranges.items():
        modality_importance[mod] = np.mean(feature_importance[start:end])
        modality_values[mod] = np.mean(X.iloc[0, start:end])

    print('\\n🔍 MODALIDADES:')
    for mod, imp in modality_importance.items():
        print(f'{mod:20}: Importance {imp:.6f} | Average Value {modality_values[mod]:+.3f}')

    # Create visualizations
    output_dir = '${path.join(uploadDir, 'xai_plots').replace(/\\/g, '/')}'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Feature importance heatmap (top 50 features)
    fig, ax = plt.subplots(figsize=(12, 8))
    top_50_indices = np.argsort(feature_importance)[-50:]
    top_50_importance = feature_importance[top_50_indices]
    top_50_values = X.iloc[0, top_50_indices].values
    
    # Create 2D heatmap data
    heatmap_data = np.column_stack([top_50_importance, top_50_values])
    
    im = ax.imshow(heatmap_data.T, cmap='RdYlBu_r', aspect='auto')
    ax.set_xlabel('Top 50 Features (by importance)')
    ax.set_ylabel('Metrics')
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Importance', 'Feature Value'])
    ax.set_title('Feature Importance vs Values Heatmap')
    
    # Add colorbar
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 2. Modality importance bar chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Importance chart
    modalities = list(modality_importance.keys())
    importances = list(modality_importance.values())
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    bars1 = ax1.bar(modalities, importances, color=colors, alpha=0.7)
    ax1.set_title('Feature Importance by Modality', fontweight='bold', fontsize=14)
    ax1.set_ylabel('Average Importance')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, imp in zip(bars1, importances):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{imp:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Values chart
    values = list(modality_values.values())
    bars2 = ax2.bar(modalities, values, color=colors, alpha=0.7)
    ax2.set_title('Average Feature Values by Modality', fontweight='bold', fontsize=14)
    ax2.set_ylabel('Average Feature Value')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, val in zip(bars2, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + (abs(height)*0.05 if height > 0 else -abs(height)*0.15),
                f'{val:.3f}', ha='center', va='bottom' if height > 0 else 'top', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/modality_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 3. Prediction confidence visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    
    labels = ['Non-Autistic', 'Autistic']
    probs = [prob_negative, prob_positive]
    colors = ['#2ECC71' if prob_negative > prob_positive else '#E74C3C', 
              '#E74C3C' if prob_positive > prob_negative else '#2ECC71']
    
    bars = ax.bar(labels, probs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    ax.set_title(f'TEA Classification Confidence\\nPrediction: {prediction}', 
                fontweight='bold', fontsize=16)
    ax.set_ylabel('Probability', fontweight='bold')
    ax.set_ylim(0, 1)
    
    # Add percentage labels
    for bar, prob in zip(bars, probs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{prob:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=14)
    
    # Add confidence level indicator
    confidence_text = 'High Confidence' if confidence > 0.7 else 'Medium Confidence' if confidence > 0.6 else 'Low Confidence'
    ax.text(0.5, 0.95, f'{confidence_text} ({confidence:.1%})', 
            transform=ax.transAxes, ha='center', va='top', 
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
            fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/prediction_confidence.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 4. Feature distribution by modality (violin plot)
    fig, ax = plt.subplots(figsize=(12, 8))
    
    modality_data = []
    modality_labels = []
    
    for mod, (start, end) in modality_ranges.items():
        data = X.iloc[0, start:end].values
        modality_data.append(data)
        modality_labels.append(mod)
    
    parts = ax.violinplot(modality_data, positions=range(len(modality_labels)), showmeans=True, showmedians=True)
    
    # Customize colors
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    
    ax.set_xticks(range(len(modality_labels)))
    ax.set_xticklabels(modality_labels, rotation=45)
    ax.set_title('Feature Value Distribution by Modality', fontweight='bold', fontsize=14)
    ax.set_ylabel('Feature Values')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 5. Top features radar chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Use top 10 features for radar
    top_10_indices = np.argsort(feature_importance)[-10:]
    top_10_names = [feature_cols[i].replace('fused_feature_', 'F') for i in top_10_indices]
    top_10_importance = feature_importance[top_10_indices]
    top_10_values = X.iloc[0, top_10_indices].values
    
    # Normalize values for radar chart
    norm_importance = (top_10_importance - top_10_importance.min()) / (top_10_importance.max() - top_10_importance.min()) if top_10_importance.max() != top_10_importance.min() else top_10_importance
    norm_values = (top_10_values - top_10_values.min()) / (top_10_values.max() - top_10_values.min()) if top_10_values.max() != top_10_values.min() else top_10_values * 0
    
    angles = np.linspace(0, 2 * pi, len(top_10_names), endpoint=False).tolist()
    
    # Close the plot
    norm_importance = np.concatenate((norm_importance, [norm_importance[0]]))
    norm_values = np.concatenate((norm_values, [norm_values[0]]))
    angles += angles[:1]
    
    ax.plot(angles, norm_importance, 'o-', linewidth=2, label='Importance', color='red')
    ax.fill(angles, norm_importance, alpha=0.25, color='red')
    ax.plot(angles, norm_values, 'o-', linewidth=2, label='Values', color='blue')
    ax.fill(angles, norm_values, alpha=0.25, color='blue')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(top_10_names)
    ax.set_title('Top 10 Features: Importance vs Values\\n(Normalized)', fontweight='bold', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/radar_chart.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Save detailed results as JSON
    xai_results = {
        'prediction': prediction,
        'confidence': float(confidence),
        'probabilities': {
            'autistic': float(prob_positive),
            'non_autistic': float(prob_negative)
        },
        'top_features': [
            {
                'name': feature_cols[idx],
                'importance': float(feature_importance[idx]),
                'value': float(X.iloc[0, idx])
            }
            for idx in top_indices
        ],
        'modality_analysis': {
            mod: {
                'importance': float(imp),
                'average_value': float(modality_values[mod])
            }
            for mod, imp in modality_importance.items()
        },
        'plots_generated': [
            'feature_heatmap.png',
            'modality_analysis.png', 
            'prediction_confidence.png',
            'feature_distribution.png',
            'radar_chart.png'
        ]
    }
    
    with open(f'{output_dir}/xai_results.json', 'w') as f:
        json.dump(xai_results, f, indent=2)
    
    print(f'\\n📊 XAI plots saved to: {output_dir}')
    print('SUCCESS: Enhanced XAI analysis completed')

except Exception as e:
    print(f"ERROR: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
`;
          
          // Write XAI script to temporary file
          const xaiScriptPath = path.join(uploadDir, 'xai_analysis.py');
          await fs.writeFile(xaiScriptPath, classifyScript, 'utf8');
          
          const xaiResult = await runPythonCommand([`"${xaiScriptPath}"`], projectRoot, venvPythonPath);
          
          // Clean up XAI script
          try {
            await fs.unlink(xaiScriptPath);
          } catch (error) {
            console.warn('Failed to delete XAI script:', error);
          }
          
          // Parse final results
          const classificationResults = parseClassificationResults(xaiResult.stdout);
          
          // Check if XAI plots were generated
          const xaiPlotsDir = path.join(uploadDir, 'xai_plots');
          let plotsInfo = null;
          
          try {
            await fs.access(xaiPlotsDir);
            const plotFiles = await fs.readdir(xaiPlotsDir);
            plotsInfo = {
              plotsDirectory: xaiPlotsDir,
              plotsGenerated: plotFiles,
              totalPlots: plotFiles.length
            };
            console.log(`📊 STEP 4: Generated ${plotFiles.length} XAI visualization plots`);
          } catch (error) {
            console.warn('No XAI plots directory found or could not access it:', error);
          }
          
          result = { 
            status: 'Enhanced XAI analysis with visualizations completed', 
            duration: xaiResult.duration,
            results: classificationResults,
            xaiPlots: plotsInfo
          };
        } catch (error) {
          throw new Error(`XAI analysis failed: ${error}`);
        }
        break;
        
      default:
        return NextResponse.json({ error: 'Invalid step' }, { status: 400 });
    }
    
    // Preserve upload directory with XAI plots for serving images
    // Only clean up the original upload files, keep XAI plots accessible
    if (step === '4') {
      try {
        // Remove only the original image file, keep xai_plots directory
        const imagePath = path.join(uploadDir, file.name);
        await fs.unlink(imagePath);
        console.log(`🧹 Cleaned up original image: ${imagePath}`);
        console.log(`📊 XAI plots preserved in: ${path.join(uploadDir, 'xai_plots')}`);
      } catch (cleanupError) {
        console.warn('Failed to cleanup original image:', cleanupError);
      }
    } else {
      console.log(`🔄 Preserving upload directory for subsequent steps: ${uploadDir}`);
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