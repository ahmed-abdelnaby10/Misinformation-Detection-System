"""
ML inference service for text classification.
Handles model loading, inference, and caching.
"""
import logging
import time
from typing import Dict, List, Tuple
import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    Pipeline,
    pipeline
)

from backend.config import settings

logger = logging.getLogger(__name__)


class MLService:
    """Service for ML model inference with support for multiple models."""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.label_map = {i: label for i, label in enumerate(settings.LABELS)}
        self.loaded = False
        
    def load_model(self, model_path: str = None):
        """
        Load the classification model and tokenizer.
        
        Args:
            model_path: Path to saved model. If None, uses settings.MODEL_PATH
                       If model doesn't exist locally, falls back to base pretrained model.
        """
        model_path = model_path or settings.MODEL_PATH
        
        try:
            # Try loading fine-tuned model
            logger.info(f"Loading model from {model_path}")
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path,
                num_labels=len(settings.LABELS)
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            logger.info(f"Loaded fine-tuned model from {model_path}")
            
        except Exception as e:
            # Fall back to base pretrained model for MVP
            logger.warning(f"Could not load fine-tuned model: {e}")
            logger.info(f"Loading base pretrained model: {settings.MODEL_NAME}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(settings.MODEL_NAME)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                settings.MODEL_NAME,
                num_labels=len(settings.LABELS),
                problem_type="single_label_classification"
            )
            logger.info("Loaded base pretrained model (zero-shot mode)")
        
        self.model.to(self.device)
        self.model.eval()
        self.loaded = True
        logger.info(f"Model loaded on device: {self.device}")
    
    def predict(
        self, 
        text: str, 
        language: str = "auto"
    ) -> Tuple[str, Dict[str, float], float, List[str]]:
        """
        Predict the class of the input text.
        
        Args:
            text: Input text to classify
            language: Language hint (en, ar, or auto)
            
        Returns:
            Tuple of (predicted_label, probabilities_dict, confidence, important_tokens)
        """
        if not self.loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        # Tokenize input
        inputs = self.tokenizer(
            text,
            max_length=settings.MAX_SEQUENCE_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            
        # Get probabilities
        probs = torch.softmax(logits, dim=-1)
        probs_np = probs.cpu().numpy()[0]
        
        # Get prediction
        predicted_idx = np.argmax(probs_np)
        predicted_label = self.label_map[predicted_idx]
        confidence = float(probs_np[predicted_idx])
        
        # Create probability dictionary
        prob_dict = {
            self.label_map[i]: float(probs_np[i]) 
            for i in range(len(settings.LABELS))
        }
        
        # Get important tokens (simple version using attention or gradients)
        # For MVP, we'll use a simpler heuristic
        important_tokens = self._extract_important_tokens(
            text, 
            inputs, 
            outputs
        )
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        logger.info(
            f"Prediction: {predicted_label} (confidence: {confidence:.3f}, "
            f"time: {processing_time:.2f}ms)"
        )
        
        return predicted_label, prob_dict, confidence, important_tokens
    
    def _extract_important_tokens(
        self, 
        text: str, 
        inputs: Dict, 
        outputs
    ) -> List[str]:
        """
        Extract important tokens using a simple heuristic.
        
        For MVP: Returns tokens with highest attention weights if available,
        otherwise falls back to splitting text and returning keyword-like tokens.
        """
        try:
            # If model has attention weights, use them
            if hasattr(outputs, 'attentions') and outputs.attentions is not None:
                # Average attention across all layers and heads
                attention = torch.stack(outputs.attentions).mean(dim=[0, 1, 2])
                attention_np = attention.cpu().numpy()
                
                # Get token ids and decode
                token_ids = inputs['input_ids'][0].cpu().numpy()
                tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
                
                # Get top-k attended tokens
                top_k = min(10, len(tokens))
                top_indices = np.argsort(attention_np)[-top_k:]
                important = [tokens[i] for i in top_indices if tokens[i] not in ['[CLS]', '[SEP]', '<s>', '</s>', '<pad>']]
                
                return important[:5]  # Return top 5
                
        except Exception as e:
            logger.debug(f"Could not extract attention-based tokens: {e}")
        
        # Fallback: Simple keyword extraction (for MVP)
        words = text.split()
        # Return longer words as they're often more meaningful
        keywords = sorted([w for w in words if len(w) > 5], key=len, reverse=True)
        return keywords[:5]
    
    def batch_predict(self, texts: List[str]) -> List[Tuple]:
        """
        Predict classes for multiple texts in batch.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of (predicted_label, probabilities, confidence, tokens) tuples
        """
        results = []
        for text in texts:
            result = self.predict(text)
            results.append(result)
        return results


# Global ML service instance
ml_service = MLService()


def get_ml_service() -> MLService:
    """Dependency for getting ML service instance."""
    return ml_service