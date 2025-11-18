"""
Language detection utilities.
"""
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def detect_language(text: str) -> str:
    """
    Detect the language of the input text.
    
    Args:
        text: Input text
        
    Returns:
        Language code (en, ar, or unknown)
    """
    try:
        from langdetect import detect, LangDetectException
        
        # Use first 500 characters for detection
        sample = text[:500]
        
        lang = detect(sample)
        
        # Map to our supported languages
        if lang in ['en']:
            return 'en'
        elif lang in ['ar']:
            return 'ar'
        else:
            logger.warning(f"Detected unsupported language: {lang}, defaulting to 'en'")
            return 'en'
            
    except LangDetectException:
        logger.warning("Language detection failed, defaulting to 'en'")
        return 'en'
    except ImportError:
        logger.error("langdetect library not installed")
        return 'unknown'


def is_arabic(text: str) -> bool:
    """Check if text contains Arabic characters."""
    arabic_chars = set(range(0x0600, 0x06FF))
    return any(ord(char) in arabic_chars for char in text)


def is_english(text: str) -> bool:
    """Check if text is primarily English."""
    # Simple heuristic: check if mostly ASCII
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    return ascii_chars / len(text) > 0.8 if text else False