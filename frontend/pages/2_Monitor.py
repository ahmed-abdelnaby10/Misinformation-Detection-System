"""
Monitor page - View system statistics and trends.
"""
import streamlit as st
import requests
import os
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

st.set_page_config(page_title="Monitor", page_icon="📊", layout="wide")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.title("📊 System Monitor")
st.markdown("View aggregated statistics and trends")

# Refresh button
col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    refresh = st.button("🔄 Refresh", use_container_width=True)
with col2:
    auto_refresh = st.checkbox("Auto-refresh", value=False)

if auto_refresh:
    import time
    time.sleep(5)
    st.rerun()

# Fetch stats from backend
try:
    response = requests.get(f"{BACKEND_URL}/api/v1/stats/overview", timeout=10)
    
    if response.status_code == 200:
        stats = response.json()
        
        # Overview metrics
        st.markdown("### 📈 Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Items Analyzed",
                f"{stats['total_items']:,}",
                help="Total number of texts analyzed"
            )
        
        with col2:
            st.metric(
                "Recent Items (24h)",
                f"{stats['recent_items_count']:,}",
                help="Items analyzed in the last 24 hours"
            )
        
        with col3:
            st.metric(
                "Avg Processing Time",
                f"{stats['avg_inference_time_ms']:.1f}ms",
                help="Average time to process each item"
            )
        
        with col4:
            unique_sources = len(stats['counts_by_source'])
            st.metric(
                "Unique Sources",
                f"{unique_sources:,}",
                help="Number of different sources"
            )
        
        st.markdown("---")
        
        # Distribution charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🏷️ Distribution by Label")
            
            if stats['counts_by_label']:
                labels = list(stats['counts_by_label'].keys())
                values = list(stats['counts_by_label'].values())
                
                colors_map = {
                    "misinformation": "#e74c3c",
                    "propaganda": "#e67e22",
                    "satire": "#f39c12",
                    "neutral": "#27ae60"
                }
                colors = [colors_map.get(label, "#3498db") for label in labels]
                
                fig = go.Figure(data=[go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.4,
                    marker=dict(colors=colors),
                    textinfo='label+percent',
                    textposition='outside'
                )])
                
                fig.update_layout(
                    height=400,
                    margin=dict(l=0, r=0, t=30, b=0),
                    showlegend=True
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Show counts
                for label, count in stats['counts_by_label'].items():
                    percentage = (count / stats['total_items'] * 100) if stats['total_items'] > 0 else 0
                    st.markdown(f"**{label.title()}**: {count:,} ({percentage:.1f}%)")
            else:
                st.info("No data available yet")
        
        with col2:
            st.markdown("#### 🌍 Distribution by Language")
            
            if stats['counts_by_language']:
                lang_labels = list(stats['counts_by_language'].keys())
                lang_values = list(stats['counts_by_language'].values())
                
                fig = go.Figure(data=[go.Bar(
                    x=lang_labels,
                    y=lang_values,
                    marker=dict(color='#3498db'),
                    text=lang_values,
                    textposition='auto'
                )])
                
                fig.update_layout(
                    height=400,
                    margin=dict(l=0, r=0, t=30, b=0),
                    xaxis=dict(title="Language"),
                    yaxis=dict(title="Count"),
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Show language names
                lang_names = {"en": "English", "ar": "Arabic", "auto": "Auto-detected"}
                for lang, count in stats['counts_by_language'].items():
                    lang_name = lang_names.get(lang, lang)
                    percentage = (count / stats['total_items'] * 100) if stats['total_items'] > 0 else 0
                    st.markdown(f"**{lang_name}**: {count:,} ({percentage:.1f}%)")
            else:
                st.info("No data available yet")
        
        st.markdown("---")
        
        # Top sources
        st.markdown("#### 🔝 Top Sources")
        
        if stats['counts_by_source']:
            # Sort by count
            sorted_sources = sorted(
                stats['counts_by_source'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
            
            source_labels = [s[0] if s[0] else "Unknown" for s in sorted_sources]
            source_values = [s[1] for s in sorted_sources]
            
            fig = go.Figure(data=[go.Bar(
                y=source_labels,
                x=source_values,
                orientation='h',
                marker=dict(color='#9b59b6'),
                text=source_values,
                textposition='auto'
            )])
            
            fig.update_layout(
                height=400,
                margin=dict(l=0, r=0, t=0, b=0),
                xaxis=dict(title="Count"),
                yaxis=dict(title="", autorange="reversed"),
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No source data available yet")
        
    else:
        st.error(f"Failed to fetch stats: {response.status_code}")

except requests.exceptions.ConnectionError:
    st.error(f"Cannot connect to backend at {BACKEND_URL}")
    st.info("Please ensure the backend is running")
except Exception as e:
    st.error(f"Error: {str(e)}")

# System health
st.markdown("---")
st.markdown("### 💚 System Health")

try:
    health_response = requests.get(f"{BACKEND_URL}/health", timeout=5)
    if health_response.status_code == 200:
        health = health_response.json()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            status = health.get("status", "unknown")
            if status == "healthy":
                st.success(f"✅ Status: {status.upper()}")
            else:
                st.warning(f"⚠️ Status: {status.upper()}")
        
        with col2:
            db_status = health.get("database", "unknown")
            if db_status == "connected":
                st.success(f"✅ Database: {db_status.upper()}")
            else:
                st.error(f"❌ Database: {db_status.upper()}")
        
        with col3:
            model_status = health.get("model", "unknown")
            if model_status == "loaded":
                st.success(f"✅ Model: {model_status.upper()}")
            else:
                st.error(f"❌ Model: {model_status.upper()}")
                
except Exception as e:
    st.error(f"Cannot check system health: {str(e)}")