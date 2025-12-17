import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# ---------------------------------------------------------
# 1. DEFINE THE MODEL ARCHITECTURE (Copied from your notebook)
# ---------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        # Calculated flatten size from your notebook
        self.fc1 = nn.Linear(128 * 28 * 28, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 32x112x112
        x = self.pool(F.relu(self.conv2(x)))  # 64x56x56
        x = self.pool(F.relu(self.conv3(x)))  # 128x28x28
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# ---------------------------------------------------------
# 2. SETUP CONFIGURATION & LOAD MODEL
# ---------------------------------------------------------
# Mapping based on your notebook: 0:glioma, 1:meningioma, 2:pituitary, 3:notumor
LABELS = {0: "Glioma", 1: "Meningioma", 2: "Pituitary Tumor", 3: "No Tumor"}

@st.cache_resource
def load_model():
    model = SimpleCNN(num_classes=4)
    # Load the weights you uploaded
    # map_location='cpu' ensures it works even if the server doesn't have a GPU
    state_dict = torch.load("../models/simplecnn_state.pth", map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    model.eval()
    return model

model = load_model()

# ---------------------------------------------------------
# 3. DEFINE IMAGE PREPROCESSING
# ---------------------------------------------------------
# Matches the validation transforms from your notebook
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ---------------------------------------------------------
# 4. BUILD THE STREAMLIT UI
# ---------------------------------------------------------
st.title("🧠 Brain Tumor Detection App")
st.write("Upload a brain MRI scan to detect potential tumors.")

uploaded_file = st.file_uploader("Choose an MRI Image", type=["jpg", "png", "jpeg", "tif"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI", use_container_width=True)
    
    # Process image and predict
    input_tensor = preprocess(image).unsqueeze(0) # Add batch dimension
    
    with torch.no_grad():
        outputs = model(input_tensor)
        # Get probabilities using Softmax
        probabilities = F.softmax(outputs, dim=1)
        
        # Get the highest probability class
        confidence, predicted_class = torch.max(probabilities, 1)
        class_idx = predicted_class.item()
        
    # Show result
    st.subheader("Prediction Results:")
    result_label = LABELS[class_idx]
    result_conf = confidence.item() * 100
    
    if class_idx == 3: # No Tumor
        st.success(f"**Diagnosis:** {result_label} ({result_conf:.2f}% Confidence)")
    else:
        st.error(f"**Diagnosis:** {result_label} ({result_conf:.2f}% Confidence)")