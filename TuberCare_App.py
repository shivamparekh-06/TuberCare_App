import streamlit as st

st.set_page_config(page_title="TuberSense AI", page_icon="🌱", layout="wide")

# Header
st.title("🌱 TuberSense AI")
st.subheader("Potato Disease Detection & Smart Farmer Advisory System")

st.markdown(
"""
TuberSense AI is an intelligent agricultural assistant that helps farmers:

✅ Detect potato leaf diseases from images  
✅ Get AI-powered treatment recommendations  
✅ Ask questions in local language chatbot  
✅ Access agricultural knowledge base  

Use the sidebar to explore features.
"""
)


# ⭐ Feature cards
col1, col2= st.columns(2)


with col1:
    st.info("📷 **Detection +  📚 AI Advisory**\n\nImage-based disease detection with treatment recommendation")

with col2:
    st.info("🤖 Farmer Chatbot\n\nAsk advisory questions in local language")


# ⭐ Divider
st.divider()

# ⭐ Workflow
st.markdown("### 🔄 System Workflow")
st.markdown(
"""
1️⃣ Upload potato leaf image  
2️⃣ Model predicts disease  
3️⃣ AI generates treatment advice  
4️⃣ Chatbot provides conversational support  
"""
)

# ⭐ Footer
st.divider()
st.caption("Prototype developed for Amd Slingshot Hackathon 🚀")