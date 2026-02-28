import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import keras

from rag_responce import generate_advice

model = keras.layers.TFSMLayer(
    "saved_model/1",
    call_endpoint="serving_default"
)

lang_map = {
    "Gujarati": "gu",
    "Hindi": "hi",
    "English": "en"
    }


st.title("🌱 Disease Detection")

# Upload image
uploaded_file = st.file_uploader("Upload potato leaf image", type=["jpg","png","jpeg"])

if uploaded_file:

    class_names = ['Potato_Early_blight','Potato_Late_blight' ,'Potato_healthy']

    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", width='stretch')

    # ⭐ Preprocess image (change size as per training)
    img = img.resize((256,256))
    img = np.array(img).astype("float32") 
    img_arr = img / 255.0
    img = np.expand_dims(img, axis=0)


    # Prediction
    pred = model(img,training=False)
    pred1 = list(pred.values())[0].numpy()
    pred = tf.nn.softmax(pred1)
    
    class_idx = np.argmax(pred)
    confidence = float(100*np.max(pred1))

    
    st.success(f"Prediction: {class_names[class_idx]}")
    st.success(f"Confidence: {round(confidence,4)}%")

    st.progress(int(confidence))

    disease=class_names[class_idx]

    st.session_state["disease"] = disease

    advice=generate_advice(disease)

    advice = advice.replace("```markdown", "").replace("```", "")

    st.markdown(advice,unsafe_allow_html=True)
    
