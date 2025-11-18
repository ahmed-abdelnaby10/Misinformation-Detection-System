"""
Training script for misinformation detection classifier.
Supports multilingual models (XLM-RoBERTa, AraBERT).
"""
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MisinfoDataset(Dataset):
    """PyTorch dataset for misinformation detection."""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class MisinfoTrainer:
    """Trainer for misinformation detection models."""
    
    def __init__(self, config_path: str = "ml/training/config_training.yaml"):
        """Initialize trainer with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_name = self.config['model']['name']
        self.max_length = self.config['model']['max_length']
        self.batch_size = self.config['training']['batch_size']
        self.epochs = self.config['training']['epochs']
        self.learning_rate = self.config['training']['learning_rate']
        
        self.label_map = {
            label: idx for idx, label in enumerate(self.config['labels'])
        }
        self.id2label = {idx: label for label, idx in self.label_map.items()}
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
    
    def load_data(self, data_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load and split data into train/val/test sets.
        
        Expected CSV format:
        - text: Text content
        - label: One of [misinformation, propaganda, satire, neutral]
        - language: Language code (en, ar)
        """
        logger.info(f"Loading data from {data_path}")
        
        df = pd.read_csv(data_path)
        
        # Validate required columns
        required_cols = ['text', 'label']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"CSV must contain columns: {required_cols}")
        
        # Map labels to integers
        df['label_id'] = df['label'].map(self.label_map)
        
        # Remove any rows with missing labels
        df = df.dropna(subset=['label_id'])
        df['label_id'] = df['label_id'].astype(int)
        
        logger.info(f"Loaded {len(df)} samples")
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")
        
        # Split data: 70% train, 15% val, 15% test
        train_df, temp_df = train_test_split(
            df, test_size=0.3, random_state=42, stratify=df['label_id']
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, random_state=42, stratify=temp_df['label_id']
        )
        
        logger.info(f"Split: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
        
        return train_df, val_df, test_df
    
    def prepare_datasets(
        self, 
        train_df: pd.DataFrame, 
        val_df: pd.DataFrame, 
        test_df: pd.DataFrame
    ) -> Tuple[MisinfoDataset, MisinfoDataset, MisinfoDataset]:
        """Prepare PyTorch datasets."""
        logger.info("Preparing datasets...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        train_dataset = MisinfoDataset(
            train_df['text'].tolist(),
            train_df['label_id'].tolist(),
            self.tokenizer,
            self.max_length
        )
        
        val_dataset = MisinfoDataset(
            val_df['text'].tolist(),
            val_df['label_id'].tolist(),
            self.tokenizer,
            self.max_length
        )
        
        test_dataset = MisinfoDataset(
            test_df['text'].tolist(),
            test_df['label_id'].tolist(),
            self.tokenizer,
            self.max_length
        )
        
        return train_dataset, val_dataset, test_dataset
    
    def train(
        self, 
        train_dataset: MisinfoDataset, 
        val_dataset: MisinfoDataset,
        output_dir: str = "./models/multilingual_classifier"
    ):
        """Train the model."""
        logger.info("Initializing model...")
        
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(self.label_map),
            id2label=self.id2label,
            label2id=self.label_map
        )
        
        model.to(self.device)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=100,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            warmup_steps=500,
            fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
            report_to="none"  # Disable wandb/tensorboard for MVP
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Train
        logger.info("Starting training...")
        trainer.train()
        
        # Save final model
        logger.info(f"Saving model to {output_dir}")
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info("Training complete!")
        
        return trainer
    
    def evaluate(self, trainer: Trainer, test_dataset: MisinfoDataset) -> Dict:
        """Evaluate model on test set."""
        logger.info("Evaluating on test set...")
        
        # Get predictions
        predictions = trainer.predict(test_dataset)
        pred_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = predictions.label_ids
        
        # Classification report
        report = classification_report(
            true_labels,
            pred_labels,
            target_names=list(self.id2label.values()),
            output_dict=True
        )
        
        logger.info("\nClassification Report:")
        print(classification_report(
            true_labels,
            pred_labels,
            target_names=list(self.id2label.values())
        ))
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, pred_labels)
        logger.info("\nConfusion Matrix:")
        logger.info(cm)
        
        return {
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "accuracy": report['accuracy']
        }


def create_sample_data():
    """Create sample training data for testing."""
    logger.info("Creating sample data...")
    
    # Sample data (in production, use real labeled datasets)
    samples = [
        # Misinformation examples
        ("Scientists confirm that drinking bleach cures COVID-19!", "misinformation"),
        ("5G towers cause coronavirus spread, research shows", "misinformation"),
        ("علماء يؤكدون أن الليمون يعالج السرطان في يومين", "misinformation"),
        
        # Propaganda examples
        ("Our glorious leader has saved the economy single-handedly!", "propaganda"),
        ("The enemy is weak and cowardly, we will crush them!", "propaganda"),
        ("قائدنا الأعظم هو المنقذ الوحيد للأمة", "propaganda"),
        
        # Satire examples
        ("Area man solves climate change by simply not thinking about it", "satire"),
        ("Local politician discovers lying gets easier with practice", "satire"),
        
        # Neutral examples
        ("The Federal Reserve raised interest rates by 0.25% today", "neutral"),
        ("Scientists published a new study in Nature Medicine", "neutral"),
        ("أعلن البنك المركزي عن زيادة أسعار الفائدة", "neutral"),
        
        # Add more samples to reach a reasonable size
    ] * 10  # Repeat for more samples
    
    df = pd.DataFrame(samples, columns=['text', 'label'])
    
    # Save to CSV
    output_path = "ml/data/sample_data.csv"
    Path("ml/data").mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    logger.info(f"Sample data saved to {output_path}")
    return output_path


def main():
    """Main training pipeline."""
    # Create sample data (replace with real data loading in production)
    data_path = create_sample_data()
    
    # Initialize trainer
    trainer_obj = MisinfoTrainer()
    
    # Load and split data
    train_df, val_df, test_df = trainer_obj.load_data(data_path)
    
    # Prepare datasets
    train_dataset, val_dataset, test_dataset = trainer_obj.prepare_datasets(
        train_df, val_df, test_df
    )
    
    # Train model
    trainer = trainer_obj.train(train_dataset, val_dataset)
    
    # Evaluate
    results = trainer_obj.evaluate(trainer, test_dataset)
    
    logger.info(f"\nFinal Accuracy: {results['accuracy']:.4f}")


if __name__ == "__main__":
    main()