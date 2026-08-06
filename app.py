import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import pickle
import numpy as np

from model import MobileNetV2GRL

# -------------------------------------------------------------
# App Setup & Class Mappings
# -------------------------------------------------------------
st.set_page_config(page_title="Cashew Leaf Disease Classifier", page_icon="🍃", layout="wide")

# Correct Alphabetical Order (matches default PyTorch/Directory index)
CLASSES = ['Anthracnose', 'Gummosis', 'Healthy', 'Leaf Miner', 'Red Rust']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_models(): 
    # Load PyTorch Feature Extractor
    model = MobileNetV2GRL(num_disease_classes=5, num_domain_classes=3)
    model.load_state_dict(torch.load("mobilenetv2_grl_cashew.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    
    # Load KNN Model
    with open("knn_cashew_classifier.pkl", "rb") as f:
        knn = pickle.load(f)
        
    return model, knn

# Image Preprocessing Transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# -------------------------------------------------------------
# Streamlit UI Layout 
# -------------------------------------------------------------
st.title("🍃 Cashew Leaf Disease Classifier")
st.markdown("Upload a cashew leaf image to run diagnosis using **MobileNetV2-GRL Feature Extraction** and **K-Nearest Neighbors (KNN)**.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload Leaf Image")
    uploaded_file = st.file_uploader("Choose a JPG or PNG image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Cashew Leaf", use_container_width=True)

with col2:
    st.subheader("Diagnosis Result")
    if uploaded_file is not None:
        if st.button("Predict Disease", type="primary"):
            try:
                model, knn = load_models()
                
                # Preprocess Image
                img_tensor = transform(image).unsqueeze(0).to(DEVICE)
                
                # Extract 256-D Embeddings
                with torch.no_grad():
                    embedding = model.extract_features(img_tensor).cpu().numpy()
                
                # KNN Prediction & Probabilities
                prediction_idx = int(knn.predict(embedding)[0])
                probabilities = knn.predict_proba(embedding)[0]
                
                predicted_class = CLASSES[prediction_idx]
                confidence = probabilities[prediction_idx] * 100
                
                # Display Results
                if predicted_class == "Healthy":
                    st.success(f"**Predicted Class:** {predicted_class}")
                else:
                    st.error(f"**Predicted Class:** {predicted_class}")
                    
                st.metric(label="Confidence Level", value=f"{confidence:.2f}%")
                
                st.subheader("Class Probabilities (KNN Neighbor Votes)")
                for cls, prob in zip(CLASSES, probabilities):
                    st.progress(float(prob), text=f"{cls}: {prob*100:.1f}%")
                    
            except Exception as e:
                st.error(f"Error executing inference: {e}")
