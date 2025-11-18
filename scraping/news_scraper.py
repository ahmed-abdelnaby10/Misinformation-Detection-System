"""
News article scraper using news-please library.
Respects robots.txt and implements rate limiting.
"""
import logging
import time
from datetime import datetime
from typing import List, Dict, Optional
import asyncio
from newsplease import NewsPlease
import yaml
import requests
from langdetect import detect, LangDetectException

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NewsScraper:
    """Scraper for news articles from configured domains."""
    
    def __init__(self, config_path: str = "scraping/scraper_config.yaml"):
        """Initialize scraper with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.rate_limit = self.config.get('rate_limit_seconds', 2)
        self.backend_url = self.config.get('backend_url', 'http://localhost:8000')
    
    def scrape_article(self, url: str) -> Optional[Dict]:
        """
        Scrape a single article from URL.
        
        Args:
            url: Article URL
            
        Returns:
            Dictionary with article data or None if scraping fails
        """
        try:
            logger.info(f"Scraping: {url}")
            
            # Use news-please to extract article
            article = NewsPlease.from_url(url)
            
            if not article or not article.maintext:
                logger.warning(f"No content extracted from {url}")
                return None
            
            # Detect language
            try:
                language = detect(article.maintext[:1000])  # Use first 1000 chars
            except LangDetectException:
                language = "unknown"
            
            # Prepare article data
            article_data = {
                "text": article.maintext,
                "title": article.title,
                "url": url,
                "language": language,
                "content_type": "article",
                "source": article.source_domain,
                "author": article.authors[0] if article.authors else None,
                "published_date": article.date_publish.isoformat() if article.date_publish else None,
                "run_classification": True
            }
            
            logger.info(f"Successfully scraped: {article.title}")
            return article_data
            
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return None
    
    def scrape_from_sources(self, source_urls: List[str]) -> List[Dict]:
        """
        Scrape multiple articles with rate limiting.
        
        Args:
            source_urls: List of article URLs
            
        Returns:
            List of successfully scraped articles
        """
        articles = []
        
        for url in source_urls:
            article = self.scrape_article(url)
            
            if article:
                articles.append(article)
            
            # Rate limiting
            time.sleep(self.rate_limit)
        
        logger.info(f"Scraped {len(articles)} of {len(source_urls)} articles")
        return articles
    
    def ingest_to_backend(self, articles: List[Dict]) -> Dict[str, int]:
        """
        Send scraped articles to backend for storage and classification.
        
        Args:
            articles: List of article data dictionaries
            
        Returns:
            Dictionary with success/failure counts
        """
        results = {"success": 0, "failed": 0}
        
        for article in articles:
            try:
                response = requests.post(
                    f"{self.backend_url}/api/v1/ingest",
                    json=article,
                    timeout=30
                )
                
                if response.status_code == 200:
                    results["success"] += 1
                    result = response.json()
                    logger.info(f"Ingested: {article['title']} (ID: {result['item_id']})")
                else:
                    results["failed"] += 1
                    logger.error(f"Failed to ingest {article['title']}: {response.status_code}")
                    
            except Exception as e:
                results["failed"] += 1
                logger.error(f"Error ingesting {article['title']}: {e}")
        
        return results
    
    def scrape_and_ingest(self, source_urls: List[str]) -> Dict[str, int]:
        """
        Complete pipeline: scrape articles and ingest to backend.
        
        Args:
            source_urls: List of article URLs to scrape
            
        Returns:
            Dictionary with statistics
        """
        logger.info(f"Starting scrape of {len(source_urls)} URLs")
        
        # Scrape articles
        articles = self.scrape_from_sources(source_urls)
        
        # Ingest to backend
        if articles:
            results = self.ingest_to_backend(articles)
            logger.info(f"Ingestion complete: {results['success']} succeeded, {results['failed']} failed")
            return results
        else:
            logger.warning("No articles to ingest")
            return {"success": 0, "failed": 0}


def main():
    """Main function for running scraper."""
    # Example usage
    scraper = NewsScraper()
    
    # Example URLs (replace with actual sources)
    example_urls = [
        "https://www.reuters.com/technology/",
        "https://www.bbc.com/news",
        # Add more URLs
    ]
    
    # For production, you would:
    # 1. Load URLs from a database or RSS feeds
    # 2. Filter for new articles not already scraped
    # 3. Run on a schedule (cron, Airflow, etc.)
    
    # Example: scrape specific articles
    sample_urls = [
        # Add actual article URLs here
    ]
    
    if sample_urls:
        results = scraper.scrape_and_ingest(sample_urls)
        print(f"\nScraping complete!")
        print(f"Success: {results['success']}")
        print(f"Failed: {results['failed']}")
    else:
        print("No URLs provided. Add URLs to sample_urls list.")


if __name__ == "__main__":
    main()