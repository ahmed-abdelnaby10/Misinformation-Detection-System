"""
API routes for data ingestion.
"""
import logging
from fastapi import APIRouter, HTTPException, Depends

from backend.api.schemas import IngestionRequest, IngestionResponse, PredictionResponse
from backend.services.ml_service import get_ml_service, MLService
from backend.db.mongodb import MongoDB

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post("", response_model=IngestionResponse)
async def ingest_item(
    request: IngestionRequest,
    ml_service: MLService = Depends(get_ml_service)
):
    """
    Ingest a new item (article, post, claim) into the database.
    Optionally runs classification if run_classification=True.
    """
    try:
        # Prepare item data
        item_data = {
            "text": request.text,
            "language": request.language,
            "content_type": request.content_type,
            "source": request.source,
            "url": request.url,
            "title": request.title,
            "published_date": request.published_date,
            "author": request.author
        }
        
        prediction_result = None
        
        # Run classification if requested
        if request.run_classification:
            try:
                prediction, probabilities, confidence, important_tokens = ml_service.predict(
                    text=request.text,
                    language=request.language
                )
                
                item_data["prediction"] = {
                    "label": prediction,
                    "probabilities": probabilities,
                    "confidence": confidence
                }
                
                prediction_result = PredictionResponse(
                    prediction=prediction,
                    probabilities=probabilities,
                    confidence=confidence,
                    explanation=important_tokens,
                    metadata={},
                    processing_time_ms=0  # Not tracked separately here
                )
                
            except Exception as e:
                logger.error(f"Classification failed during ingestion: {e}")
                # Continue with ingestion even if classification fails
        
        # Insert into database
        item_id = await MongoDB.insert_item(item_data)
        
        return IngestionResponse(
            item_id=item_id,
            status="success",
            prediction=prediction_result
        )
        
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")