"""
Model Compression Techniques: Quantization and Pruning

This module compresses trained CNN models for deployment on resource-constrained VPS environments. 
It applies two levels of post-training quantization:
  1. Dynamic range — weights are quantized, activations stay float32
  2. Full integer (int8) — both weights and activations are quantized

The goal is to reduce model size and inference cost while keeping accuracy loss within acceptable bounds.
"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
import json
import time

class CNNCompressor:
    
    def __init__(self, model_path, label_encoder_path):
        """Load the trained Keras model and its label encoder.
        
        Load with compile=False to avoid compatibility issues between training and inference environments, 
        Then recompile with the same loss and metrics used during training.
        """
        self.original_model = keras.models.load_model(model_path, compile=False)
        
        # Recompile to evaluate accuracy before and after compression
        self.original_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        import joblib
        self.label_encoder = joblib.load(label_encoder_path)
        
        logger.info(f"Loaded model from {model_path}")
    
    def quantize_model(self):
        """Apply dynamic range quantization.
        
        This is the simplest quantization method.
        It converts float32 weights to int8 at rest, but performs computation in float32 at inference time.
        Typically gives ~2-4x size reduction with negligible accuracy loss.
        """
        logger.info("Applying dynamic range quantization...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(self.original_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        quantized_tflite = converter.convert()
        
        logger.info("✓ Model quantized (dynamic range)")
        return quantized_tflite
    
    def quantize_model_full(self, X_train_sample):
        """Apply full integer quantization.
        
        This converts the entire model to int8 operations,
        Which requires a representative dataset so the converter can calibrate the quantization ranges for each layer's activations. 
        Falls back to dynamic range if full quantization fails.
        """
        logger.info("Applying full integer quantization...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(self.original_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Provide a small slice of real training data for calibration
        def representative_dataset():
            for i in range(min(100, len(X_train_sample))):
                yield [X_train_sample[i:i+1].astype(np.float32)]
        
        converter.representative_dataset = representative_dataset
        
        # Force all ops to use int8, but keep float32 at I/O boundaries
        # so the rest of the pipeline doesn't need changes
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
        
        try:
            quantized_tflite = converter.convert()
            logger.info("Model fully quantized (int8)")
            return quantized_tflite
        except Exception as e:
            logger.warning(f"Full quantization failed: {e}")
            logger.info("Falling back to dynamic range quantization")
            return self.quantize_model()
    
    def evaluate_compression(self, X_test, y_test, compressed_model, model_type):
        """Evaluate the compressed model's accuracy and inference speed.
        
        Handles both TFLite (bytes) and Keras model objects transparently.
        For TFLite models, Manually runs each sample through the interpreter since TFLite doesn't have a batch predict method.
        """
        logger.info(f"Evaluating {model_type} model...")
        
        if isinstance(compressed_model, bytes):
            # TFLite model — use the TFLite interpreter for inference
            interpreter = tf.lite.Interpreter(model_content=compressed_model)
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            predictions = []
            start_time = time.time()
            
            # Process each sample individually through the interpreter
            for sample in X_test:
                interpreter.set_tensor(input_details[0]['index'], 
                                      sample.reshape(1, -1).astype(np.float32))
                interpreter.invoke()
                output = interpreter.get_tensor(output_details[0]['index'])
                predictions.append(np.argmax(output))
            
            inference_time = (time.time() - start_time) / len(X_test) * 1000
            accuracy = np.mean(np.array(predictions) == y_test)
            
        else:
            # Standard Keras model — use the built-in predict method
            start_time = time.time()
            y_pred_proba = compressed_model.predict(X_test, verbose=0)
            inference_time = (time.time() - start_time) / len(X_test) * 1000
            
            y_pred = np.argmax(y_pred_proba, axis=1)
            accuracy = np.mean(y_pred == y_test)
        
        results = {
            'model_type': model_type,
            'accuracy': float(accuracy),
            'inference_time_ms': float(inference_time)
        }
        
        logger.info(f"✓ {model_type} - Accuracy: {accuracy*100:.2f}%, "
                   f"Inference: {inference_time:.3f}ms")
        
        return results
    
    def get_model_size(self, model_data):
        """Calculate model size.
        
        For TFLite models (bytes), we simply measure the byte length.
        For Keras models, we save to a temp file and check its disk size.
        """
        if isinstance(model_data, bytes):
            return len(model_data) / (1024 * 1024)
        else:
            import tempfile
            import os
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = os.path.join(tmpdir, 'temp_model.keras')
                model_data.save(tmp_path)
                size_mb = os.path.getsize(tmp_path) / (1024 * 1024)
            return size_mb


# Main compression runs all three CNN architectures through both quantization methods and prints a comparison table
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("CNN MODEL COMPRESSION")
    print("="*70)
    
    # Load test data for evaluation and a training sample for calibration
    print("\nLoading test data...")
    test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
    feature_cols = [col for col in test_df.columns 
                   if col not in ['attack_type', 'source_file']]
    
    X_test = test_df[feature_cols].values.astype('float32')
    
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(test_df['attack_type'])
    y_test = le.transform(test_df['attack_type'])
    
    # Takes a small training sample for the full integer quantization calibration step
    train_df = pd.read_csv('src/preprocessing/data/processed/selected_train.csv').sample(1000, random_state=42)
    X_train_sample = train_df[feature_cols].values.astype('float32')
    
    print("✓ Data loaded")
    
    # Go through all three CNN architectures and compress each one
    models_to_compress = [
        ('ultra_light', 'cnn_ultra_light'),
        ('standard', 'cnn_standard'),
        ('enhanced', 'cnn_enhanced')
    ]
    
    all_results = []
    
    for arch_name, model_name in models_to_compress:
        print("\n" + "="*70)
        print(f"COMPRESSING: {arch_name.upper().replace('_', ' ')} CNN")
        print("="*70)
        
        try:
            compressor = CNNCompressor(
                model_path=f'models/cnn_{arch_name}/{model_name}.keras',
                label_encoder_path=f'models/cnn_{arch_name}/{model_name}_label_encoder.pkl'
            )
            
            # Measure the original model's size for comparison
            original_size = compressor.get_model_size(compressor.original_model)
            
            # Evaluate the original model
            print("\nOriginal Model:")
            original_results = compressor.evaluate_compression(
                X_test, y_test, compressor.original_model, 'Original'
            )
            original_results['size_mb'] = original_size
            
            # Apply dynamic range quantization and evaluate
            print("\nApplying Dynamic Range Quantization...")
            quantized_model = compressor.quantize_model()
            quantized_size = compressor.get_model_size(quantized_model)
            
            quantized_results = compressor.evaluate_compression(
                X_test, y_test, quantized_model, 'Quantized (Dynamic)'
            )
            quantized_results['size_mb'] = quantized_size
            
            # Apply full integer quantization and evaluate
            print("\nApplying Full Integer Quantization...")
            quantized_full = compressor.quantize_model_full(X_train_sample)
            quantized_full_size = compressor.get_model_size(quantized_full)
            
            quantized_full_results = compressor.evaluate_compression(
                X_test, y_test, quantized_full, 'Quantized (Full Int8)'
            )
            quantized_full_results['size_mb'] = quantized_full_size
            
            # Save the compressed models to disk
            output_dir = Path(f'models/compressed')
            output_dir.mkdir(parents=True, exist_ok=True)
            
            with open(output_dir / f'{model_name}_quantized_dynamic.tflite', 'wb') as f:
                f.write(quantized_model)
            
            with open(output_dir / f'{model_name}_quantized_int8.tflite', 'wb') as f:
                f.write(quantized_full)
            
            logger.info(f"✓ Compressed models saved to {output_dir}")
            
            # Store results for the final summary
            all_results.append({
                'architecture': arch_name,
                'original': original_results,
                'quantized_dynamic': quantized_results,
                'quantized_int8': quantized_full_results
            })
            
            # Print a comparison table
            print("\n" + "="*70)
            print(f"COMPRESSION RESULTS: {arch_name.upper()}")
            print("="*70)
            
            comparison = pd.DataFrame([
                {
                    'Model Type': 'Original',
                    'Accuracy (%)': f"{original_results['accuracy']*100:.2f}",
                    'Inference (ms)': f"{original_results['inference_time_ms']:.3f}",
                    'Size (MB)': f"{original_results['size_mb']:.2f}",
                    'Size Reduction': '0%'
                },
                {
                    'Model Type': 'Quantized (Dynamic)',
                    'Accuracy (%)': f"{quantized_results['accuracy']*100:.2f}",
                    'Inference (ms)': f"{quantized_results['inference_time_ms']:.3f}",
                    'Size (MB)': f"{quantized_results['size_mb']:.2f}",
                    'Size Reduction': f"{(1 - quantized_results['size_mb']/original_results['size_mb'])*100:.1f}%"
                },
                {
                    'Model Type': 'Quantized (Int8)',
                    'Accuracy (%)': f"{quantized_full_results['accuracy']*100:.2f}",
                    'Inference (ms)': f"{quantized_full_results['inference_time_ms']:.3f}",
                    'Size (MB)': f"{quantized_full_results['size_mb']:.2f}",
                    'Size Reduction': f"{(1 - quantized_full_results['size_mb']/original_results['size_mb'])*100:.1f}%"
                }
            ])
            
            print("\n", comparison.to_string(index=False))
            
        except Exception as e:
            logger.error(f"Error compressing {arch_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print the overall summary
    if all_results:
        print("\n" + "="*70)
        print("OVERALL COMPRESSION SUMMARY")
        print("="*70)
        
        summary_data = []
        for result in all_results:
            arch = result['architecture']
            orig = result['original']
            quant_dyn = result['quantized_dynamic']
            quant_int8 = result['quantized_int8']
            
            summary_data.append({
                'Architecture': arch.replace('_', ' ').title(),
                'Original Size (MB)': f"{orig['size_mb']:.2f}",
                'Dynamic Quant (MB)': f"{quant_dyn['size_mb']:.2f}",
                'Int8 Quant (MB)': f"{quant_int8['size_mb']:.2f}",
                'Best Compression': f"{(1 - quant_int8['size_mb']/orig['size_mb'])*100:.1f}%",
                'Accuracy Loss': f"{(orig['accuracy'] - quant_int8['accuracy'])*100:.2f}%"
            })
        
        summary_df = pd.DataFrame(summary_data)
        print("\n", summary_df.to_string(index=False))
        
        # Save the full results as a JSON
        output_path = Path('results/compression/compression_results.json')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"\nCompression results saved to {output_path}")
        
        print("\nCNN compression complete!")
        print("\nQuantized models saved to models/compressed/")
    else:
        print("\nNo models were compressed successfully")