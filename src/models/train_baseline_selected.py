"""
Train Baseline Models on SelectKBest Features

This uses the BaselineModelTrainer class to train, evaluate, and visualise all baseline ML models on the SelectKBest reduced dataset. 
This provide data to compare against PCA reduced baselines to determine the best feature selection approach for the pipeline.
"""
from baseline_models import BaselineModelTrainer
from loguru import logger
import sys

logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")

print("\n" + "="*70)
print("BASELINE MODEL TRAINING - SELECTKBEST DATASET")
print("="*70)

try:
    # Set up the trainer and point it at the SelectKBest datasets
    trainer = BaselineModelTrainer()
    
    trainer.load_data(
        train_path='src/preprocessing/data/processed/selected_train.csv',
        val_path='src/preprocessing/data/processed/selected_val.csv',
        test_path='src/preprocessing/data/processed/selected_test.csv'
    )
    
    # Train all configured models and evaluate them
    trainer.initialize_models()
    trainer.train_all()
    
    # Generate comparison tables and visualisations
    df_comparison = trainer.compare_models()
    trainer.plot_comparison()
    
    # Show the confusion matrix for whichever model achieved the highest accuracy
    best_model_name = max(trainer.results.items(), 
                         key=lambda x: x[1]['test']['accuracy'])[0]
    trainer.plot_confusion_matrix(best_model_name)
    
    # Save results
    trainer.save_results(output_dir='results/baseline_selected')
    
    print("\nSelectKBest baseline training complete!")
    
except Exception as e:
    logger.error(f"Error: {e}")
    import traceback
    traceback.print_exc()