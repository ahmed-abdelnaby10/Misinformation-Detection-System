"""
Samples page - Browse analyzed items with filters.
"""
import streamlit as st
import requests
import os
import pandas as pd

st.set_page_config(page_title="Samples", page_icon="📝", layout="wide")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.title("📝 Sample Items")
st.markdown("Browse and filter analyzed content")

# Filters
col1, col2, col3, col4 = st.columns([2, 2, 1, 1])

with col1:
    label_filter = st.selectbox(
        "Filter by Label",
        options=["All", "misinformation", "propaganda", "satire", "neutral"]
    )

with col2:
    language_filter = st.selectbox(
        "Filter by Language",
        options=["All", "en", "ar", "auto"]
    )

with col3:
    page_size = st.selectbox(
        "Items per page",
        options=[10, 25, 50, 100],
        index=2
    )

with col4:
    page = st.number_input("Page", min_value=1, value=1, step=1)

# Fetch items from backend
try:
    params = {
        "page": page,
        "page_size": page_size
    }
    
    if label_filter != "All":
        params["label"] = label_filter
    
    if language_filter != "All":
        params["language"] = language_filter
    
    response = requests.get(
        f"{BACKEND_URL}/api/v1/items",
        params=params,
        timeout=10
    )
    
    if response.status_code == 200:
        data = response.json()
        items = data["items"]
        total = data["total"]
        total_pages = data["total_pages"]
        
        # Display summary
        st.markdown(f"**Showing {len(items)} of {total:,} items** (Page {page} of {total_pages})")
        
        if items:
            # Display items
            for idx, item in enumerate(items):
                with st.expander(
                    f"**{idx + 1}.** {item['prediction'] if item['prediction'] else 'Not classified'} | "
                    f"{item['content_type']} | {item['language']}"
                ):
                    # Item details
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.markdown("#### Text")
                        st.markdown(item['text'][:500] + ("..." if len(item['text']) > 500 else ""))
                    
                    with col2:
                        st.markdown("#### Details")
                        st.markdown(f"**ID:** `{item['id']}`")
                        st.markdown(f"**Language:** {item['language']}")
                        st.markdown(f"**Type:** {item['content_type']}")
                        
                        if item['source']:
                            st.markdown(f"**Source:** {item['source']}")
                        
                        if item['url']:
                            st.markdown(f"**URL:** [{item['url']}]({item['url']})")
                        
                        st.markdown(f"**Created:** {item['created_at']}")
                    
                    # Prediction details
                    if item['prediction']:
                        st.markdown("---")
                        st.markdown("#### Prediction")
                        
                        # Color coding
                        colors = {
                            "misinformation": "#e74c3c",
                            "propaganda": "#e67e22",
                            "satire": "#f39c12",
                            "neutral": "#27ae60"
                        }
                        
                        color = colors.get(item['prediction'], "#3498db")
                        
                        st.markdown(
                            f'<div style="background-color: {color}22; padding: 1rem; border-radius: 5px; border-left: 4px solid {color};">'
                            f'<strong>Label:</strong> {item["prediction"].upper()}'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                        
                        if item['probabilities']:
                            st.markdown("**Probabilities:**")
                            for label, prob in item['probabilities'].items():
                                st.progress(prob, text=f"{label}: {prob:.1%}")
            
            # Pagination controls
            st.markdown("---")
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col1:
                if page > 1:
                    if st.button("⬅️ Previous"):
                        st.query_params.update(page=page - 1)
                        st.rerun()
            
            with col2:
                st.markdown(f"<center>Page {page} of {total_pages}</center>", unsafe_allow_html=True)
            
            with col3:
                if page < total_pages:
                    if st.button("Next ➡️"):
                        st.query_params.update(page=page + 1)
                        st.rerun()
        else:
            st.info("No items found matching the filters")
    
    else:
        st.error(f"Failed to fetch items: {response.status_code}")

except requests.exceptions.ConnectionError:
    st.error(f"Cannot connect to backend at {BACKEND_URL}")
    st.info("Please ensure the backend is running")
except Exception as e:
    st.error(f"Error: {str(e)}")