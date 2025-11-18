"""
Explainability utilities for model predictions.
"""
import logging
from typing import List, Dict
import numpy as np

logger = logging.getLogger(__name__)


class ExplainabilityService:
    """Service for generating explanations for predictions."""
    
    @staticmethod
    def generate_explanation(
        text: str,
        prediction: str,
        probabilities: Dict[str, float],
        important_tokens: List[str]
    ) -> Dict:
        """
        Generate a human-readable explanation for a prediction.
        
        Args:
            text: Original input text
            prediction: Predicted label
            probabilities: Probability scores per class
            important_tokens: List of important tokens/phrases
            
        Returns:
            Dictionary with explanation details
        """
        # Sort probabilities
        sorted_probs = sorted(
            probabilities.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Generate explanation text
        if probabilities[prediction] > 0.8:
            confidence_text = "high confidence"
        elif probabilities[prediction] > 0.6:
            confidence_text = "moderate confidence"
        else:
            confidence_text = "low confidence"
        
        # Check for competing hypotheses
        competing = []
        for label, prob in sorted_probs[1:]:
            if prob > 0.2:  # Threshold for mentioning alternative
                competing.append(f"{label} ({prob:.1%})")
        
        explanation = {
            "summary": f"Classified as '{prediction}' with {confidence_text}",
            "confidence_level": confidence_text,
            "key_indicators": important_tokens,
            "alternative_interpretations": competing,
            "probability_breakdown": sorted_probs
        }
        
        return explanation
    
    @staticmethod
    def highlight_spans(text: str, important_tokens: List[str]) -> List[Dict]:
        """
        Identify spans in text that correspond to important tokens.
        
        Returns list of dicts with 'start', 'end', 'text' keys for highlighting.
        """
        spans = []
        text_lower = text.lower()
        
        for token in important_tokens:
            token_lower = token.lower().strip('▁')  # Remove subword prefix
            
            start = 0
            while True:
                idx = text_lower.find(token_lower, start)
                if idx == -1:
                    break
                    
                spans.append({
                    "start": idx,
                    "end": idx + len(token_lower),
                    "text": text[idx:idx + len(token_lower)]
                })
                
                start = idx + len(token_lower)
        
        # Sort by position and remove overlaps
        spans.sort(key=lambda x: x['start'])
        
        return spans[:10]  # Limit to 10 highlights