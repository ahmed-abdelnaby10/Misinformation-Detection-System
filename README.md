# AI-Powered Misinformation & Propaganda Detection System

A complete end-to-end system for detecting misinformation, propaganda, satire, and neutral content in English and Arabic.

## Architecture

- **Backend**: FastAPI + MongoDB + Transformers (XLM-RoBERTa/AraBERT)
- **Frontend**: Streamlit (easily replaceable with React)
- **ML Pipeline**: Offline training with Hugging Face Transformers
- **Data Collection**: News scraping + Social media integration (placeholders)

## Quick Start

### Prerequisites

- Python 3.10+
- MongoDB (or use Docker)
- CUDA-capable GPU (optional, for faster inference)

### Installation

1. **Clone the repository**

```bash
git clone <repo-url>
cd misinformation-detection
```

2. **Set up environment**

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install backend dependencies
cd backend
pip install -r requirements.txt
cd ..

# Install frontend dependencies
cd frontend
pip install -r requirements.txt
cd ..

# Install ML dependencies
cd ml
pip install torch transformers scikit-learn pandas pyyaml
cd ..

# Install scraping dependencies
pip install news-please langdetect pyyaml
```

3. **Configure environment**

```bash
cp .env.example .env
# Edit .env with your configuration
```

4. **Start MongoDB**

```bash
# Option 1: Using Docker
docker-compose up -d mongodb

# Option 2: Local MongoDB
mongod --dbpath /path/to/data
```

### Running the System

#### Option 1: Using Docker (Recommended)

```bash
# Build and start all services
docker-compose up --build

# Access:
# - Backend API: http://localhost:8000
# - API Docs: http://localhost:8000/docs
# - Frontend: http://localhost:8501
```

#### Option 2: Manual Start

**Terminal 1 - Backend:**

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 - Frontend:**

```bash
cd frontend
streamlit run app_streamlit.py
```

### Training a Model

```bash
# Prepare training data (see ml/data/)
# Then run training:
cd ml/training
python train_classifier.py

# The trained model will be saved to models/multilingual_classifier/
```

### Data Collection

**News Scraping:**

```bash
cd scraping
python news_scraper.py
```

**Social Media** (after configuring API keys):

```bash
# Edit scraping/scraper_config.yaml with your API keys
python social_media_placeholder.py
```

## API Endpoints

### Classification

- `POST /api/v1/classify` - Classify text

```json
{
  "text": "Your text here",
  "language": "en",
  "content_type": "article"
}
```

### Ingestion

- `POST /api/v1/ingest` - Ingest and classify content

```json
{
  "text": "Article text",
  "language": "en",
  "content_type": "article",
  "source": "example.com",
  "run_classification": true
}
```

### Monitoring

- `GET /api/v1/stats/overview` - Get system statistics
- `GET /api/v1/items?page=1&page_size=50` - Get analyzed items

## Project Structure

```
misinformation-detection/
├── backend/           # FastAPI backend
├── frontend/          # Streamlit frontend
├── ml/               # Training and evaluation
├── scraping/         # Data collection scripts
├── utils/            # Shared utilities
├── models/           # Trained models
└── logs/             # Application logs
```

## Features

✅ Multilingual support (English + Arabic)
✅ Multi-class classification (misinformation, propaganda, satire, neutral)
✅ Real-time inference via REST API
✅ MongoDB storage with aggregation
✅ Explainability (important tokens/phrases)
✅ Monitoring dashboard
✅ News scraping pipeline
✅ LLM integration for zero-shot labeling
✅ Training pipeline with Hugging Face

## Future Enhancements

- [ ] Add more languages (French, Spanish, etc.)
- [ ] Emotion analysis integration
- [ ] Fact-checking API integration
- [ ] User feedback loop
- [ ] Model versioning and A/B testing
- [ ] Real-time streaming pipeline
- [ ] React frontend replacement
- [ ] Kubernetes deployment

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a pull request.
