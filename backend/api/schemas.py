"""
Pydantic schemas for request/response validation.
"""
from datetime import datetime
from typing import Optional, Dict, List
from pydantic import BaseModel, Field, HttpUrl


class ClassificationRequest(BaseModel):
    """Request schema for text classification."""
    text: str = Field(..., min_length=1, max_length=50000, description="Text to classify")
    language: Optional[str] = Field("auto", description="Language code: en, ar, or auto")
    content_type: Optional[str] = Field("article", description="Type: claim, article, social_post")
    source: Optional[str] = Field(None, description="Source name or platform")
    url: Optional[HttpUrl] = Field(None, description="Original URL")
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "Breaking: Miracle cure discovered for all diseases!",
                "language": "en",
                "content_type": "claim",
                "source": "unknown_blog"
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for classification results."""
    prediction: str = Field(..., description="Predicted label")
    probabilities: Dict[str, float] = Field(..., description="Probability scores per class")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")
    explanation: List[str] = Field(default_factory=list, description="Important tokens/phrases")
    metadata: Dict = Field(default_factory=dict, description="Additional metadata")
    processing_time_ms: float = Field(..., description="Inference time in milliseconds")


class IngestionRequest(BaseModel):
    """Request schema for bulk data ingestion."""
    text: str
    language: str
    content_type: str
    source: Optional[str] = None
    url: Optional[str] = None
    title: Optional[str] = None
    published_date: Optional[datetime] = None
    author: Optional[str] = None
    run_classification: bool = True


class IngestionResponse(BaseModel):
    """Response schema for ingestion."""
    item_id: str
    status: str
    prediction: Optional[PredictionResponse] = None


class ItemResponse(BaseModel):
    """Schema for retrieved items."""
    id: str
    text: str
    language: str
    content_type: str
    source: Optional[str]
    url: Optional[str]
    prediction: Optional[str]
    probabilities: Optional[Dict[str, float]]
    created_at: datetime
    

class StatsOverview(BaseModel):
    """Aggregated statistics."""
    total_items: int
    counts_by_label: Dict[str, int]
    counts_by_language: Dict[str, int]
    counts_by_source: Dict[str, int]
    avg_inference_time_ms: float
    recent_items_count: int


class PaginatedResponse(BaseModel):
    """Paginated response wrapper."""
    items: List[ItemResponse]
    total: int
    page: int
    page_size: int
    total_pages: int