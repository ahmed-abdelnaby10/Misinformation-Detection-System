"""
MongoDB connection and helper functions using motor (async driver).
"""
import logging
from datetime import datetime
from typing import Optional, List, Dict
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo.errors import ConnectionFailure

from backend.config import settings

logger = logging.getLogger(__name__)


class MongoDB:
    """MongoDB connection manager."""
    
    client: Optional[AsyncIOMotorClient] = None
    db: Optional[AsyncIOMotorDatabase] = None
    
    @classmethod
    async def connect(cls):
        """Establish MongoDB connection."""
        try:
            cls.client = AsyncIOMotorClient(settings.MONGODB_URI)
            cls.db = cls.client[settings.MONGODB_DB_NAME]
            
            # Test connection
            await cls.client.admin.command('ping')
            logger.info(f"Connected to MongoDB: {settings.MONGODB_DB_NAME}")
            
            # Create indexes
            await cls._create_indexes()
            
        except ConnectionFailure as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
    
    @classmethod
    async def _create_indexes(cls):
        """Create database indexes for performance."""
        items_collection = cls.db.items
        
        # Index on created_at for time-based queries
        await items_collection.create_index([("created_at", -1)])
        
        # Index on prediction label for filtering
        await items_collection.create_index("prediction.label")
        
        # Index on language
        await items_collection.create_index("language")
        
        # Text index for search (optional)
        await items_collection.create_index([("text", "text")])
        
        logger.info("Database indexes created")
    
    @classmethod
    async def close(cls):
        """Close MongoDB connection."""
        if cls.client:
            cls.client.close()
            logger.info("MongoDB connection closed")
    
    @classmethod
    async def insert_item(cls, data: dict) -> str:
        """Insert a new item into the database."""
        data["created_at"] = datetime.utcnow()
        result = await cls.db.items.insert_one(data)
        return str(result.inserted_id)
    
    @classmethod
    async def update_prediction(cls, item_id: str, prediction_data: dict):
        """Update an item with prediction results."""
        await cls.db.items.update_one(
            {"_id": item_id},
            {"$set": {
                "prediction": prediction_data,
                "updated_at": datetime.utcnow()
            }}
        )
    
    @classmethod
    async def get_items(
        cls, 
        skip: int = 0, 
        limit: int = 50,
        label_filter: Optional[str] = None,
        language_filter: Optional[str] = None
    ) -> List[Dict]:
        """Retrieve items with pagination and filters."""
        query = {}
        if label_filter:
            query["prediction.label"] = label_filter
        if language_filter:
            query["language"] = language_filter
        
        cursor = cls.db.items.find(query).sort("created_at", -1).skip(skip).limit(limit)
        items = await cursor.to_list(length=limit)
        
        # Convert ObjectId to string
        for item in items:
            item["id"] = str(item.pop("_id"))
        
        return items
    
    @classmethod
    async def count_items(cls, query: dict = None) -> int:
        """Count items matching query."""
        query = query or {}
        return await cls.db.items.count_documents(query)
    
    @classmethod
    async def get_stats(cls) -> Dict:
        """Get aggregated statistics."""
        pipeline = [
            {
                "$facet": {
                    "by_label": [
                        {"$group": {"_id": "$prediction.label", "count": {"$sum": 1}}}
                    ],
                    "by_language": [
                        {"$group": {"_id": "$language", "count": {"$sum": 1}}}
                    ],
                    "by_source": [
                        {"$group": {"_id": "$source", "count": {"$sum": 1}}},
                        {"$sort": {"count": -1}},
                        {"$limit": 10}
                    ],
                    "avg_time": [
                        {"$group": {"_id": None, "avg": {"$avg": "$prediction.processing_time_ms"}}}
                    ]
                }
            }
        ]
        
        result = await cls.db.items.aggregate(pipeline).to_list(length=1)
        
        if not result:
            return {
                "by_label": {},
                "by_language": {},
                "by_source": {},
                "avg_inference_time_ms": 0
            }
        
        stats = result[0]
        
        return {
            "by_label": {item["_id"]: item["count"] for item in stats.get("by_label", []) if item["_id"]},
            "by_language": {item["_id"]: item["count"] for item in stats.get("by_language", [])},
            "by_source": {item["_id"]: item["count"] for item in stats.get("by_source", []) if item["_id"]},
            "avg_inference_time_ms": stats.get("avg_time", [{}])[0].get("avg", 0) or 0
        }


# Convenience functions
async def get_db():
    """Dependency for getting database instance."""
    return MongoDB.db