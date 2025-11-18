"""
API routes for text classification.
"""
import logging
import time
from fastapi import APIRouter, HTTPException, Depends

from backend.api.schemas import ClassificationRequest, PredictionResponse
from backend.services.ml_service import get_ml_service, MLService
from backend.services.explainability import ExplainabilityService
from backend.db.mongodb import MongoDB

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/classify", tags=["Classification"])


@router.post("", response_model=PredictionResponse)
async def classify_text(
    request: ClassificationRequest,
    ml_service: MLService = Depends(get_ml_service)
):
    """
    Classify input text into one of the categories:
    - misinformation
    - propaganda
    - satire
    - neutral
    
    Returns prediction with probabilities and explanation.
    """
    try:
        start_time = time.time()
        
        # Run prediction
        prediction, probabilities, confidence, important_tokens = ml_service.predict(
            text=request.text,
            language=request.language
        )
        
        processing_time_ms = (time.time() - start_time) * 1000
        
        # Generate explanation
        explainability = ExplainabilityService()
        explanation_data = explainability.generate_explanation(
            text=request.text,
            prediction=prediction,
            probabilities=probabilities,
            important_tokens=important_tokens
        )
        
        # Store in database (async)
        item_data = {
            "text": request.text,
            "language": request.language,
            "content_type": request.content_type,
            "source": request.source,
            "url": str(request.url) if request.url else None,
            "prediction": {
                "label": prediction,
                "probabilities": probabilities,
                "confidence": confidence,
                "processing_time_ms": processing_time_ms
            }
        }
        
        try:
            await MongoDB.insert_item(item_data)
        except Exception as e:
            logger.error(f"Failed to store prediction in database: {e}")
            # Don't fail the request if DB write fails
        
        # Prepare response
        response = PredictionResponse(
            prediction=prediction,
            probabilities=probabilities,
            confidence=confidence,
            explanation=important_tokens,
            metadata=explanation_data,
            processing_time_ms=processing_time_ms
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Classification error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}") 