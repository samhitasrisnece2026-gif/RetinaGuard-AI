
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

st.set_page_config(page_title="RetinaGuard AI")
st.title("RetinaGuard AI")
st.subheader("Retinal Image Screening Research Prototype")

st.warning(
    "Research prototype only. Not a medical diagnostic tool. "
    "Consult a qualified eye-care professional."
)

model_path = Path("artifacts/retinaguard_model.pth")

@st.cache_resource
def load_model():
    if not model_path.exists():
        return None

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, 5
    )
    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )
    model.eval()
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

uploaded = st.file_uploader(
    "Upload a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded retinal image")

    model = load_model()

    if model is None:
        st.info(
            "Model training is not completed yet. "
            "Please train the model before using predictions."
        )
    else:
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, prediction = probabilities.max(1)

        grades = [
            "No DR",
            "Mild DR",
            "Moderate DR",
            "Severe DR",
            "Proliferative DR"
        ]

        st.write("Predicted grade:", grades[prediction.item()])
        st.write("Model confidence:", f"{confidence.item():.2%}")

        st.warning(
            "Experimental prediction only. "
            "Professional review is necessary."
        )

