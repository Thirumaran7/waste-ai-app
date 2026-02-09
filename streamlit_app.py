import streamlit as st
import joblib
import numpy as np
import google.generativeai as genai
import os
from dotenv import load_dotenv

# --- CONFIGURATION ---
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model_llm = genai.GenerativeModel("gemini-2.5-flash")

# Page Setup
st.set_page_config(page_title="Waste Reduction AI", page_icon="♻", layout="wide")

# Custom Styles 
st.markdown("""
    <style>
    .main { background: #0f172a; color: #f8fafc; }
    .stNumberInput, .stSlider { margin-bottom: 20px; }
    h1 { background: linear-gradient(135deg, #00ff88 0%, #00bdff 100%); 
         -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800; }
    .status-box { padding: 20px; border-radius: 15px; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER ---
st.markdown("<h1>♻ Waste Reduction AI</h1>", unsafe_allow_html=True)
st.caption("Intelligent E-Waste Analysis Ecosystem | Capstone Project")

# --- LAYOUT: SIDEBAR INPUTS ---
st.sidebar.header("📍 Municipal Data Input")
with st.sidebar:
    pop = st.number_input("Population Density", value=8500)
    eff = st.slider("Municipal Efficiency (1-10)", 1, 10, 8)
    cost = st.number_input("Cost Per Ton ($)", value=2800)
    aware = st.number_input("Awareness Campaigns", value=18)
    land = st.number_input("Landfill Capacity", value=65000)
    
    analyze_btn = st.button("Analyze & Explain", type="primary")

# --- MAIN DASHBOARD ---
col1, col2 = st.columns([1, 1.5])

if analyze_btn:
    try:
        # 1. ML PREDICTION
        model = joblib.load("waste_model.pkl")
        features = np.array([[pop, eff, cost, aware, land]])
        prediction = model.predict(features)[0]
        rate = round(float(prediction), 2)

        with col1:
            st.subheader("📊 Prediction Results")
            st.metric(label="Recycling Rate Percentage", value=f"{rate}%")
            # Visual progress bar
            st.progress(rate / 100)
            
            if rate > 70:
                st.success("High Efficiency Detected")
            elif rate > 40:
                st.warning("Moderate Efficiency")
            else:
                st.error("Low Efficiency - Action Required")

        with col2:
            st.subheader("🤖 Gemini Expert Insights")
            with st.spinner("AI is analyzing recycling patterns..."):
                prompt = (f"You are an e-waste management expert. The model predicted a {rate}% "
                          "recycling rate. Explain what this means and provide 2 tech-focused steps to improve.")
                
                response = model_llm.generate_content(prompt)
                st.markdown(f"<div class='status-box'>{response.text}</div>", unsafe_allow_html=True)
                
                # Report Download
                report_content = f"WASTE AI REPORT\nRate: {rate}%\n\nAnalysis:\n{response.text}"
                st.download_button("↓ Download Report", report_content, file_name="Waste_AI_Report.txt")

    except Exception as e:
        st.error(f"Error: {str(e)}")
else:
    st.info("👈 Adjust the municipal metrics in the sidebar and click **Analyze & Explain** to begin the AI assessment.")

st.divider()
st.markdown("<div style='text-align: center; opacity: 0.5; font-size: 12px;'></div>", unsafe_allow_html=True)