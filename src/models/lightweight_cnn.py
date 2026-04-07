"""
Lightweight 1D CNN for DDoS detection
Inspired by LUCID but enhanced for multi-class classification
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path
from loguru import logger
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns

class LightweightCNN:
    """Lightweight 1D CNN for multi-class DDoS detection"""
    
    def __init__(self, input_shape, num_classes=3, model_name='lightweight_cnn'):
        """
        Initialize CNN
        
        Args:
            input_shape: Shape of input features (n_features,)
            num_classes: Number of attack classes
            model_name: Name for saving model
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_name = model_name
        self.model = None
        self.history = None
        self.label_encoder = LabelEncoder()
        
        logger.info(f"Initialized {model_name} for {num_classes} classes")
        logger.info(f"Input shape: {input_shape}")
    
    def build_model(self, architecture='standard'):
        """
        Build CNN architecture
        
        Args:
            architecture: 'ultra_light', 'standard', or 'enhanced'
        """
        logger.info(f"Building {architecture} CNN architecture...")
        
        if architecture == 'ultra_light':
            self.model = self._build_ultra_light()
        elif architecture == 'standard':
            self.model = self._build_standard()
        elif architecture == 'enhanced':
            self.model = self._build_enhanced()
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Count parameters
        total_params = self.model.count_params()
        logger.info(f"✓ Model built with {total_params:,} parameters")
        
        return self.model
    
    def _build_ultra_light(self):
        """
        Ultra-lightweight model (<5000 parameters)
        Inspired by LUCID
        """
        model = models.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # Reshape for 1D convolution
            layers.Reshape((self.input_shape[0], 1)),
            
            # Conv block 1
            layers.Conv1D(filters=32, kernel_size=3, activation='relu', padding='same'),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.2),
            
            # Conv block 2
            layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
            layers.GlobalAveragePooling1D(),
            
            # Dense layers
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ], name='ultra_light_cnn')
        
        return model
    
    def _build_standard(self):
        """
        Standard lightweight model (~10k-20k parameters)
        Balance between accuracy and efficiency
        """
        model = models.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # Reshape for 1D convolution
            layers.Reshape((self.input_shape[0], 1)),
            
            # Conv block 1
            layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.25),
            
            # Conv block 2
            layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.25),
            
            # Conv block 3
            layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
            layers.GlobalAveragePooling1D(),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.4),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ], name='standard_cnn')
        
        return model
    
    def _build_enhanced(self):
        """
        Enhanced model with residual connections (~30k-50k parameters)
        Higher accuracy, still lightweight
        """
        inputs = layers.Input(shape=self.input_shape)
        
        # Reshape
        x = layers.Reshape((self.input_shape[0], 1))(inputs)
        
        # Block 1
        conv1 = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
        conv1 = layers.BatchNormalization()(conv1)
        pool1 = layers.MaxPooling1D(2)(conv1)
        pool1 = layers.Dropout(0.25)(pool1)
        
        # Block 2 with residual
        conv2 = layers.Conv1D(128, 3, padding='same', activation='relu')(pool1)
        conv2 = layers.BatchNormalization()(conv2)
        conv2 = layers.Conv1D(128, 3, padding='same', activation='relu')(conv2)
        conv2 = layers.BatchNormalization()(conv2)
        
        # Residual connection
        residual = layers.Conv1D(128, 1, padding='same')(pool1)
        merged = layers.Add()([conv2, residual])
        pool2 = layers.MaxPooling1D(2)(merged)
        pool2 = layers.Dropout(0.3)(pool2)
        
        # Block 3
        conv3 = layers.Conv1D(64, 3, padding='same', activation='relu')(pool2)
        conv3 = layers.BatchNormalization()(conv3)
        gap = layers.GlobalAveragePooling1D()(conv3)
        
        # Dense layers
        dense1 = layers.Dense(128, activation='relu')(gap)
        dense1 = layers.Dropout(0.4)(dense1)
        dense2 = layers.Dense(64, activation='relu')(dense1)
        dense2 = layers.Dropout(0.3)(dense2)
        outputs = layers.Dense(self.num_classes, activation='softmax')(dense2)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='enhanced_cnn')
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """Compile model with optimizer and loss"""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"✓ Model compiled with Adam optimizer (lr={learning_rate})")
    
    def load_data(self, train_path, val_path, test_path, target_col='attack_type'):
        """Load and prepare data"""
        logger.info("Loading datasets...")
        
        # Load data
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        
        # Separate features and target
        feature_cols = [col for col in train_df.columns 
                       if col not in [target_col, 'source_file']]
        
        self.X_train = train_df[feature_cols].values.astype('float32')
        self.X_val = val_df[feature_cols].values.astype('float32')
        self.X_test = test_df[feature_cols].values.astype('float32')
        
        # Encode labels
        self.label_encoder.fit(train_df[target_col])
        self.y_train = self.label_encoder.transform(train_df[target_col])
        self.y_val = self.label_encoder.transform(val_df[target_col])
        self.y_test = self.label_encoder.transform(test_df[target_col])
        
        self.class_names = self.label_encoder.classes_
        
        logger.info(f"✓ Data loaded:")
        logger.info(f"  Training:   {self.X_train.shape}")
        logger.info(f"  Validation: {self.X_val.shape}")
        logger.info(f"  Testing:    {self.X_test.shape}")
        logger.info(f"  Classes:    {list(self.class_names)}")
    
    def train(self, epochs=50, batch_size=128, patience=10):
        """
        Train the model
        
        Args:
            epochs: Maximum number of epochs
            batch_size: Batch size for training
            patience: Early stopping patience
        """
        logger.info(f"Training model for up to {epochs} epochs...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                f'models/checkpoints/{self.model_name}_best.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Create checkpoints directory
        Path('models/checkpoints').mkdir(parents=True, exist_ok=True)
        
        # Train
        start_time = time.time()
        
        self.history = self.model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        training_time = time.time() - start_time
        
        logger.info(f"✓ Training complete in {training_time:.2f}s")
        
        return self.history
    
    def evaluate(self):
        """Evaluate model on test set"""
        logger.info("Evaluating model on test set...")
        
        # Test set evaluation
        start_time = time.time()
        y_pred_proba = self.model.predict(self.X_test, verbose=0)
        inference_time = (time.time() - start_time) / len(self.X_test) * 1000  # ms per sample
        
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        
        results = {
            'test_accuracy': float(accuracy),
            'test_loss': float(self.model.evaluate(self.X_test, self.y_test, verbose=0)[0]),
            'inference_time_ms': float(inference_time),
            'predictions': y_pred.tolist(),
            'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist()
        }
        
        # Classification report
        class_report = classification_report(
            self.y_test, y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        results['classification_report'] = class_report
        
        logger.info(f"✓ Test Accuracy: {accuracy*100:.2f}%")
        logger.info(f"✓ Inference time: {inference_time:.3f}ms per sample")
        
        # Print detailed report
        print("\n" + "="*70)
        print("CLASSIFICATION REPORT")
        print("="*70)
        print(classification_report(self.y_test, y_pred, 
                                    target_names=self.class_names,
                                    zero_division=0))
        
        return results
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            logger.warning("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training', linewidth=2)
        axes[0].plot(self.history.history['val_accuracy'], label='Validation', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Loss
        axes[1].plot(self.history.history['loss'], label='Training', linewidth=2)
        axes[1].plot(self.history.history['val_loss'], label='Validation', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        output_path = Path(f'results/figures/cnn_training_history_{self.model_name}.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Training history saved to {output_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, results):
        """Plot confusion matrix"""
        cm = np.array(results['confusion_matrix'])
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.title(f'Confusion Matrix - {self.model_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = Path(f'results/figures/cnn_confusion_matrix_{self.model_name}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Confusion matrix saved to {output_path}")
        
        plt.show()
    
    def save_model(self, output_dir='models/cnn'):
        """Save trained model"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = output_dir / f'{self.model_name}.keras'
        self.model.save(model_path)
        logger.info(f"✓ Model saved to {model_path}")
        
        # Save label encoder
        import joblib
        encoder_path = output_dir / f'{self.model_name}_label_encoder.pkl'
        joblib.dump(self.label_encoder, encoder_path)
        logger.info(f"✓ Label encoder saved to {encoder_path}")
    
    def get_model_size(self):
        """Calculate model size in MB"""
        import tempfile
        import os
        
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, 'temp_model.keras')
            self.model.save(tmp_path)
            size_mb = os.path.getsize(tmp_path) / (1024 * 1024)
        
        return size_mb


# Main training script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    logger.add("logs/cnn_training.log", rotation="10 MB")
    
    # Set random seeds
    np.random.seed(42)
    tf.random.set_seed(42)
    
    print("\n" + "="*70)
    print("LIGHTWEIGHT CNN TRAINING")
    print("="*70)
    
    # Train all three architectures on SelectKBest features
    architectures = ['ultra_light', 'standard', 'enhanced']
    
    all_results = {}
    
    for arch in architectures:
        print("\n" + "="*70)
        print(f"Training {arch.upper().replace('_', ' ')} CNN")
        print("="*70)
        
        try:
            # Initialize CNN
            cnn = LightweightCNN(
                input_shape=(29,),  # 29 SelectKBest features (Unnamed:0 removed)
                num_classes=3,
                model_name=f'cnn_{arch}'
            )
            
            # Build and compile
            cnn.build_model(architecture=arch)
            cnn.compile_model(learning_rate=0.001)
            
            # Model summary
            print("\n📋 Model Architecture:")
            cnn.model.summary()
            
            # Load data
            cnn.load_data(
                train_path='src/preprocessing/data/processed/selected_train.csv',
                val_path='src/preprocessing/data/processed/selected_val.csv',
                test_path='src/preprocessing/data/processed/selected_test.csv'
            )
            
            # Train
            print(f"\n🔄 Training {arch} model...")
            cnn.train(epochs=50, batch_size=128, patience=10)
            
            # Evaluate
            print(f"\n📊 Evaluating {arch} model...")
            results = cnn.evaluate()
            
            # Calculate model size
            model_size = cnn.get_model_size()
            results['model_size_mb'] = model_size
            results['total_parameters'] = int(cnn.model.count_params())
            
            print(f"\n✅ {arch.upper()} CNN Results:")
            print(f"  Test Accuracy:    {results['test_accuracy']*100:.2f}%")
            print(f"  Inference Time:   {results['inference_time_ms']:.3f}ms")
            print(f"  Model Size:       {model_size:.2f}MB")
            print(f"  Total Parameters: {results['total_parameters']:,}")
            
            # Plot
            cnn.plot_training_history()
            cnn.plot_confusion_matrix(results)
            
            # Save
            cnn.save_model(output_dir=f'models/cnn_{arch}')
            
            # Store results
            all_results[arch] = results
            
        except Exception as e:
            logger.error(f"Error training {arch}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Compare all architectures
    print("\n" + "="*70)
    print("CNN ARCHITECTURE COMPARISON")
    print("="*70)
    
    comparison_data = []
    for arch, results in all_results.items():
        comparison_data.append({
            'Architecture': arch.replace('_', ' ').title(),
            'Accuracy (%)': f"{results['test_accuracy']*100:.2f}",
            'Inference (ms)': f"{results['inference_time_ms']:.3f}",
            'Size (MB)': f"{results['model_size_mb']:.2f}",
            'Parameters': f"{results['total_parameters']:,}"
        })
    
    df_comparison = pd.DataFrame(comparison_data)
    print("\n", df_comparison.to_string(index=False))
    
    # Save comparison
    with open('results/cnn/cnn_comparison.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n✅ CNN training complete!")