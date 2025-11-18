"""
Quick Check page - Analyze text in real-time.
"""
import streamlit as st
import requests
import os
import time
import plotly.graph_objects as go

st.set_page_config(page_title="Quick Check", page_icon="🔍", layout="wide")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.title("🔍 Quick Check")
st.markdown("Analyze any text for misinformation, propaganda, or satire.")

# Input section
st.markdown("### Input Text")

col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    language = st.selectbox(
        "Language",
        options=["auto", "en", "ar"],
        format_func=lambda x: {"auto": "Auto-detect", "en": "English", "ar": "Arabic"}[x]
    )

with col2:
    content_type = st.selectbox(
        "Content Type",
        options=["claim", "article", "social_post"],
        format_func=lambda x: x.replace("_", " ").title()
    )

with col3:
    source = st.text_input("Source (optional)", placeholder="e.g., Twitter")

# Text input
text_input = st.text_area(
    "Enter text to analyze",
    height=200,
    placeholder="Paste the text you want to analyze here...",
    help="Enter a claim, article, or social media post"
)

url_input = st.text_input("URL (optional)", placeholder="https://example.com/article")

# Analyze button
analyze_button = st.button("🔬 Analyze", type="primary", use_container_width=True)

if analyze_button:
    if not text_input.strip():
        st.error("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing text..."):
            try:
                # Prepare request
                payload = {
                    "text": text_input,
                    "language": language,
                    "content_type": content_type,
                    "source": source if source else None,
                    "url": url_input if url_input else None
                }
                
                # Call backend API
                start_time = time.time()
                response = requests.post(
                    f"{BACKEND_URL}/api/v1/classify",
                    json=payload,
                    timeout=30
                )
                elapsed_time = time.time() - start_time
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.success("✅ Analysis Complete!")
                    
                    # Results section
                    st.markdown("---")
                    st.markdown("### 📊 Results")
                    
                    # Main prediction
                    prediction = result["prediction"]
                    confidence = result["confidence"]
                    
                    # Color coding for predictions
                    colors = {
                        "misinformation": "#e74c3c",
                        "propaganda": "#e67e22",
                        "satire": "#f39c12",
                        "neutral": "#27ae60"
                    }
                    
                    icons = {
                        "misinformation": "🚫",
                        "propaganda": "📢",
                        "satire": "😄",
                        "neutral": "✅"
                    }
                    
                    # Display prediction with color
                    color = colors.get(prediction, "#3498db")
                    icon = icons.get(prediction, "🔍")
                    
                    st.markdown(
                        f"""
                        <div style="background-color: {color}22; padding: 2rem; border-radius: 10px; border-left: 5px solid {color};">
                            <h2 style="margin: 0; color: {color};">{icon} {prediction.upper()}</h2>
                            <p style="margin: 0.5rem 0 0 0; font-size: 1.2rem;">Confidence: {confidence:.1%}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    st.markdown("")
                    
                    # Probability breakdown
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.markdown("#### Probability Breakdown")
                        probabilities = result["probabilities"]
                        
                        # Create bar chart
                        fig = go.Figure(data=[
                            go.Bar(
                                x=list(probabilities.values()),
                                y=list(probabilities.keys()),
                                orientation='h',
                                marker=dict(
                                    color=[colors.get(k, "#3498db") for k in probabilities.keys()]
                                ),
                                text=[f"{v:.1%}" for v in probabilities.values()],
                                textposition='auto',
                            )
                        ])
                        
                        fig.update_layout(
                            height=300,
                            margin=dict(l=0, r=0, t=0, b=0),
                            xaxis=dict(title="Probability", range=[0, 1]),
                            yaxis=dict(title=""),
                            showlegend=False
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.markdown("#### Key Indicators")
                        explanation = result.get("explanation", [])
                        
                        if explanation:
                            st.markdown("Words/phrases that influenced the prediction:")
                            for token in explanation[:10]:
                                st.markdown(f"- `{token}`")
                        else:
                            st.info("No specific indicators identified")
                    
                    # Metadata section
                    with st.expander("📋 Additional Details"):
                        metadata = result.get("metadata", {})
                        
                        st.markdown(f"**Processing Time:** {result['processing_time_ms']:.2f}ms")
                        st.markdown(f"**Confidence Level:** {metadata.get('confidence_level', 'N/A')}")
                        
                        alternatives = metadata.get("alternative_interpretations", [])
                        if alternatives:
                            st.markdown("**Alternative Interpretations:**")
                            for alt in alternatives:
                                st.markdown(f"- {alt}")
                        
                        st.markdown(f"**Text Length:** {len(text_input)} characters")
                        st.markdown(f"**Language:** {language}")
                        st.markdown(f"**Content Type:** {content_type}")
                    
                else:
                    st.error(f"Error: {response.status_code} - {response.text}")
                    
            except requests.exceptions.Timeout:
                st.error("Request timed out. The backend may be overloaded.")
            except requests.exceptions.ConnectionError:
                st.error(f"Cannot connect to backend at {BACKEND_URL}. Please ensure it's running.")
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

# Examples section
st.markdown("---")
st.markdown("### 💡 Example Texts")

examples = {
    "Misinformation (English)": "Scientists confirm that drinking bleach cures all diseases! Share this before they delete it!",
    "Propaganda (English)": "Our glorious leader has single-handedly saved the economy while the corrupt opposition tries to destroy our nation!",
    "Satire (English)": "Local man discovers that avoiding problems makes them disappear, plans to apply technique to climate change.",
    "Neutral (English)": "The Federal Reserve announced a 0.25% interest rate increase following yesterday's meeting.",
    "Misinformation (Arabic)": "علماء يؤكدون أن شرب الليمون يعالج السرطان في يومين! انشر قبل الحذف!",
    "Neutral (Arabic)": "أعلن البنك المركزي عن زيادة أسعار الفائدة بنسبة ربع نقطة مئوية."
}

cols = st.columns(3)
for idx, (label, example_text) in enumerate(examples.items()):
    with cols[idx % 3]:
        if st.button(label, key=f"example_{idx}"):
            st.session_state.example_text = example_text
            st.rerun()

# Load example if selected
if "example_text" in st.session_state:
    st.info(f"Example loaded! Click 'Analyze' to run.")
    text_input = st.session_state.example_text
    del st.session_state.example_text