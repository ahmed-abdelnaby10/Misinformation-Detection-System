"""
Data preparation utilities for training.
Includes functions for loading various datasets and preprocessing.
"""
import logging
from pathlib import Path
from typing import List, Dict
import pandas as pd
import requests
from io import StringIO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load and preprocess various misinformation detection datasets."""
    
    @staticmethod
    def load_liar_dataset() -> pd.DataFrame:
        """
        Load LIAR dataset for fake news detection.
        
        Note: For actual use, download from:
        https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
        """
        logger.info("LIAR dataset loader - placeholder")
        logger.info("Download from: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip")
        
        # TODO: Implement actual loading
        # The LIAR dataset has 6 labels that can be mapped to our 4 labels
        # pants-fire, false, barely-true -> misinformation
        # half-true -> neutral (or misinformation depending on strictness)
        # mostly-true, true -> neutral
        
        return pd.DataFrame()
    
    @staticmethod
    def load_fakenewsnet() -> pd.DataFrame:
        """
        Load FakeNewsNet dataset.
        
        Note: Clone repo from:
        https://github.com/KaiDMML/FakeNewsNet
        """
        logger.info("FakeNewsNet dataset loader - placeholder")
        return pd.DataFrame()
    
    @staticmethod
    def load_propaganda_dataset() -> pd.DataFrame:
        """
        Load propaganda techniques corpus.
        
        Note: Available from SemEval-2020 Task 11
        https://propaganda.qcri.org/semeval2020-task11/
        """
        logger.info("Propaganda dataset loader - placeholder")
        return pd.DataFrame()
    
    @staticmethod
    def combine_datasets(datasets: List[pd.DataFrame]) -> pd.DataFrame:
        """
        Combine multiple datasets and standardize format.
        
        Expected output format:
        - text: str
        - label: str (misinformation|propaganda|satire|neutral)
        - language: str
        - source: str (dataset name)
        """
        combined = pd.concat(datasets, ignore_index=True)
        
        # Deduplicate
        combined = combined.drop_duplicates(subset=['text'])
        
        # Shuffle
        combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
        
        logger.info(f"Combined dataset size: {len(combined)}")
        logger.info(f"Label distribution:\n{combined['label'].value_counts()}")
        
        return combined


def preprocess_text(text: str) -> str:
    """
    Preprocess text for training.
    
    Args:
        text: Raw input text
        
    Returns:
        Cleaned text
    """
    import re
    
    # Remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove very short texts
    if len(text.split()) < 5:
        return ""
    
    return text


def main():
    """Example usage of data preparation utilities."""
    loader = DatasetLoader()
    
    # In production, load actual datasets
    # liar_df = loader.load_liar_dataset()
    # fakenews_df = loader.load_fakenewsnet()
    # propaganda_df = loader.load_propaganda_dataset()
    
    # datasets = [liar_df, fakenews_df, propaganda_df]
    # combined_df = loader.combine_datasets(datasets)
    
    # Save processed data
    # combined_df.to_csv("ml/data/processed/combined_train.csv", index=False)
    
    print("Data preparation utilities ready.")
    print("Implement actual dataset loaders for production use.")


if __name__ == "__main__":
    main()