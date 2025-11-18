"""
Main Streamlit application - Entry point.
This is a thin client that only calls backend APIs.
"""
import streamlit as st

# Configure page
st.set_page_config(
    page_title="Misinformation Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Main page
st.markdown('<div class="main-header">🔍 AI-Powered Misinformation Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Multilingual system for detecting misinformation, propaganda, and satire</div>', unsafe_allow_html=True)

st.markdown("""
### Welcome to the Misinformation Detection System

This system uses advanced AI models to analyze text content in **English and Arabic** and classify it into:

- 🚫 **Misinformation**: False or misleading information
- 📢 **Propaganda**: Biased or manipulative messaging
- 😄 **Satire**: Humorous or ironic content
- ✅ **Neutral**: Factual, unbiased content

#### Features:
- **Quick Check**: Analyze any text instantly
- **Monitor**: View aggregated statistics and trends
- **Samples**: Browse analyzed content with filters

#### Getting Started:
1. Navigate to **Quick Check** in the sidebar to analyze text
2. Visit **Monitor** to see system statistics
3. Browse **Samples** to view analyzed items

---

**Backend API Status:**
""")

# Check backend health
import requests
import os

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

try:
    response = requests.get(f"{BACKEND_URL}/health", timeout=5)
    if response.status_code == 200:
        health = response.json()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Status", health.get("status", "unknown").upper())
        with col2:
            st.metric("Database", health.get("database", "unknown").upper())
        with col3:
            st.metric("ML Model", health.get("model", "unknown").upper())
    else:
        st.error(f"Backend returned status code: {response.status_code}")
except Exception as e:
    st.error(f"⚠️ Cannot connect to backend at {BACKEND_URL}")
    st.info("Please ensure the backend is running: `uvicorn backend.main:app --reload`")

st.markdown("---")
st.markdown("**Navigate using the sidebar** →")