import streamlit as st
import torch
from PIL import Image
from predict import predict_image, predict_video
from model import TrueViewNetLite_v4  # Ensure this matches your model definition

# --- Device configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load model safely ---
model = TrueViewNetLite_v4()
model.to(device)
checkpoint_path = "trueview_v4.pth"

# Safe loading
checkpoint = torch.load(checkpoint_path, map_location=device)
missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
print("Missing keys:", missing_keys)
print("Unexpected keys:", unexpected_keys)
model.eval()  # Set model to evaluation mode

# --- Streamlit App ---
st.title("TrueView AI - Fake Media Detection")

option = st.selectbox("Choose Input Type:", ["Image", "Video"])

if option == "Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Predict
        prob = predict_image(uploaded_file)  # Returns a tensor
        prob_value = prob.item()  # Convert tensor to float
        st.write(f"Fake Probability: {prob_value * 100:.2f}%")

elif option == "Video":
    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        st.video(uploaded_file)
        
        # Predict
        prob = predict_video(uploaded_file)  # Returns a tensor
        prob_value = prob.item()  # Convert tensor to float
        st.write(f"Fake Probability: {prob_value * 100:.2f}%")
