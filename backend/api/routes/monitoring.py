"""
API routes for monitoring and statistics.
"""
import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from backend.api.schemas import StatsOverview, ItemResponse, PaginatedResponse
from backend.db.mongodb import MongoDB

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Monitoring"])


@router.get("/stats/overview", response_model=StatsOverview)
async def get_stats_overview():
    """
    Get aggregated statistics about analyzed items.
    """
    try:
        stats = await MongoDB.get_stats()
        total_items = await MongoDB.count_items()
        
        # Count recent items (last 24 hours)
        from datetime import datetime, timedelta
        yesterday = datetime.utcnow() - timedelta(days=1)
        recent_count = await MongoDB.count_items({"created_at": {"$gte": yesterday}})
        
        return StatsOverview(
            total_items=total_items,
            counts_by_label=stats["by_label"],
            counts_by_language=stats["by_language"],
            counts_by_source=stats["by_source"],
            avg_inference_time_ms=stats["avg_inference_time_ms"],
            recent_items_count=recent_count
        )
        
    except Exception as e:
        logger.error(f"Error fetching stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to fetch statistics")


@router.get("/items", response_model=PaginatedResponse)
async def get_items(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=100, description="Items per page"),
    label: Optional[str] = Query(None, description="Filter by label"),
    language: Optional[str] = Query(None, description="Filter by language")
):
    """
    Get paginated list of analyzed items with optional filters.
    """
    try:
        skip = (page - 1) * page_size
        
        items = await MongoDB.get_items(
            skip=skip,
            limit=page_size,
            label_filter=label,
            language_filter=language
        )
        
        # Build query for count
        query = {}
        if label:
            query["prediction.label"] = label
        if language:
            query["language"] = language
        
        total = await MongoDB.count_items(query)
        total_pages = (total + page_size - 1) // page_size
        
        # Convert to response schema
        item_responses = []
        for item in items:
            item_responses.append(ItemResponse(
                id=item.get("id"),
                text=item.get("text", "")[:500],  # Truncate for list view
                language=item.get("language", "unknown"),
                content_type=item.get("content_type", "unknown"),
                source=item.get("source"),
                url=item.get("url"),
                prediction=item.get("prediction", {}).get("label"),
                probabilities=item.get("prediction", {}).get("probabilities", {}),
                created_at=item.get("created_at")
            ))
        return PaginatedResponse(
            items=item_responses,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages
        )
    except Exception as e:
        logger.error(f"Error fetching items: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to fetch items")