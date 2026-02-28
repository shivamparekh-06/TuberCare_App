import streamlit as st
from rag_responce import chat_local


lang_map = {
    "Gujarati": "gu",
    "Hindi": "hi",
    "English": "en"
    }

st.title("🤖 Farmer Assistant")

if "disease" not in st.session_state:
    st.warning("Please detect disease first from Detection page")
else:
    disease = st.session_state["disease"]

    st.markdown("### Ask Assistant")

    lang = st.selectbox(
    "Select Language",
    ["Gujarati", "Hindi", "English"]
    )

    target_lang = lang_map[lang]

    st.session_state.lang = target_lang

    user_input = st.text_input("Ask your question")

    if st.button("Ask Assistant") and user_input:
        response = chat_local(user_input, st.session_state["disease"],target_lang)
        st.write(response)
    