"""
LLM integration utilities for zero-shot labeling and data augmentation.
Supports OpenAI API and other LLM providers.
"""
import logging
import os
from typing import List, Dict, Optional
import json
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMService:
    """Service for interacting with LLMs for various tasks."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        Initialize LLM service.
        
        Args:
            api_key: OpenAI API key (reads from env if not provided)
            model: Model name to use
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if not self.api_key:
            logger.warning("No OpenAI API key provided. LLM features will not work.")
    
    def zero_shot_classify(self, text: str, language: str = "en") -> Dict:
        """
        Use LLM for zero-shot classification of text.
        
        Args:
            text: Text to classify
            language: Language code (en or ar)
            
        Returns:
            Dictionary with predicted label and reasoning
        """
        if not self.api_key:
            raise ValueError("OpenAI API key not configured")
        
        # Prepare prompt based on language
        if language == "ar":
            prompt = self._get_arabic_classification_prompt(text)
        else:
            prompt = self._get_english_classification_prompt(text)
        
        try:
            # Make API call
            import openai
            openai.api_key = self.api_key
            
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert at detecting misinformation, propaganda, and satire."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            result_text = response.choices[0].message.content
            
            # Parse response
            result = self._parse_classification_response(result_text)
            
            logger.info(f"LLM classified as: {result['label']}")
            return result
            
        except Exception as e:
            logger.error(f"LLM classification error: {e}")
            return {
                "label": "neutral",
                "confidence": 0.0,
                "reasoning": f"Error: {str(e)}"
            }
    
    def _get_english_classification_prompt(self, text: str) -> str:
        """Generate classification prompt for English text."""
        return f"""Analyze the following text and classify it into ONE of these categories:

1. **misinformation** - False or misleading information presented as fact
2. **propaganda** - Biased or manipulative messaging designed to influence opinion
3. **satire** - Humorous or ironic content that uses exaggeration
4. **neutral** - Factual, balanced reporting or neutral content

Text to analyze:
\"\"\"
{text}
\"\"\"

Respond in JSON format:
{{
    "label": "one of: misinformation, propaganda, satire, neutral",
    "confidence": "high, medium, or low",
    "reasoning": "brief explanation of your classification"
}}"""
    
    def _get_arabic_classification_prompt(self, text: str) -> str:
        """Generate classification prompt for Arabic text."""
        return f"""قم بتحليل النص التالي وتصنيفه إلى واحدة من هذه الفئات:

1. **معلومات مضللة** (misinformation) - معلومات خاطئة أو مضللة
2. **دعاية** (propaganda) - رسائل متحيزة أو تلاعبية
3. **سخرية** (satire) - محتوى ساخر أو ساخر
4. **محايد** (neutral) - محتوى واقعي ومحايد

النص المراد تحليله:
\"\"\"
{text}
\"\"\"

الرد بتنسيق JSON:
{{
    "label": "one of: misinformation, propaganda, satire, neutral",
    "confidence": "high, medium, or low",
    "reasoning": "brief explanation in English"
}}"""
    
    def _parse_classification_response(self, response_text: str) -> Dict:
        """Parse LLM response into structured format."""
        try:
            # Try to parse as JSON
            # Remove markdown code blocks if present
            cleaned = response_text.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            
            result = json.loads(cleaned.strip())
            
            # Validate label
            valid_labels = ["misinformation", "propaganda", "satire", "neutral"]
            if result.get("label") not in valid_labels:
                logger.warning(f"Invalid label from LLM: {result.get('label')}")
                result["label"] = "neutral"
            
            return result
            
        except json.JSONDecodeError:
            logger.error(f"Failed to parse LLM response: {response_text}")
            return {
                "label": "neutral",
                "confidence": "low",
                "reasoning": "Failed to parse LLM response"
            }
    
    def generate_paraphrases(self, text: str, num_paraphrases: int = 3) -> List[str]:
        """
        Generate paraphrases for data augmentation.
        
        Args:
            text: Original text
            num_paraphrases: Number of paraphrases to generate
            
        Returns:
            List of paraphrased texts
        """
        if not self.api_key:
            raise ValueError("OpenAI API key not configured")
        
        prompt = f"""Generate {num_paraphrases} different paraphrases of the following text.
Keep the same meaning and tone, but vary the wording.

Original text:
\"\"\"{text}\"\"\"

Respond with a JSON array of paraphrases:
["paraphrase 1", "paraphrase 2", ...]"""
        
        try:
            import openai
            openai.api_key = self.api_key
            
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that generates paraphrases."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            result_text = response.choices[0].message.content
            
            # Parse JSON array
            cleaned = result_text.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            
            paraphrases = json.loads(cleaned.strip())
            
            return paraphrases[:num_paraphrases]
            
        except Exception as e:
            logger.error(f"Paraphrase generation error: {e}")
            return []
    
    def explain_propaganda_techniques(self, text: str) -> str:
        """
        Use LLM to identify and explain propaganda techniques in text.
        
        Returns detailed explanation of propaganda techniques if present.
        """
        if not self.api_key:
            raise ValueError("OpenAI API key not configured")
        
        prompt = f"""Analyze the following text for propaganda techniques. Common techniques include:
- Loaded language
- Name calling/labeling
- Repetition
- Appeal to fear
- Appeal to authority
- Bandwagon
- Glittering generalities
- Transfer
- Testimonial
- Plain folks
- Card stacking

If propaganda techniques are present, identify and explain them.
If no propaganda is present, say so.

Text:
\"\"\"{text}\"\"\"

Provide a detailed analysis:"""
        
        try:
            import openai
            openai.api_key = self.api_key
            
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in propaganda analysis and media literacy."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=800
            )
            
            explanation = response.choices[0].message.content
            return explanation
            
        except Exception as e:
            logger.error(f"Propaganda explanation error: {e}")
            return f"Error generating explanation: {str(e)}"
    
    def batch_label_dataset(
        self, 
        texts: List[str], 
        batch_size: int = 5,
        delay: float = 1.0
    ) -> List[Dict]:
        """
        Label a batch of texts using LLM (for creating training data).
        
        Args:
            texts: List of texts to label
            batch_size: Number of texts to process before delay
            delay: Delay in seconds between batches (for rate limiting)
            
        Returns:
            List of dictionaries with labels and reasoning
        """
        results = []
        
        for i, text in enumerate(texts):
            result = self.zero_shot_classify(text)
            results.append(result)
            
            # Rate limiting
            if (i + 1) % batch_size == 0:
                logger.info(f"Processed {i + 1}/{len(texts)} texts, pausing...")
                time.sleep(delay)
        
        return results


def example_usage():
    """Example usage of LLM utilities."""
    
    # Initialize service
    llm = LLMService(model="gpt-4")
    
    # Example 1: Zero-shot classification
    sample_text = "Scientists have discovered that 5G towers cause COVID-19!"
    result = llm.zero_shot_classify(sample_text)
    print(f"Classification: {result['label']}")
    print(f"Reasoning: {result['reasoning']}")
    
    # Example 2: Generate paraphrases
    paraphrases = llm.generate_paraphrases(sample_text, num_paraphrases=3)
    print(f"\nParaphrases:")
    for i, p in enumerate(paraphrases, 1):
        print(f"{i}. {p}")
    
    # Example 3: Explain propaganda
    propaganda_text = "Our glorious leader is the only one who can save us from the evil opposition!"
    explanation = llm.explain_propaganda_techniques(propaganda_text)
    print(f"\nPropaganda Analysis:\n{explanation}")


if __name__ == "__main__":
    # Check if API key is available
    if os.getenv("OPENAI_API_KEY"):
        example_usage()
    else:
        print("Set OPENAI_API_KEY environment variable to use LLM features")