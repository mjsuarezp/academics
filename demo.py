import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pyngrok import ngrok

classes = ["Angry", "Happy", "Sad", "Surprise", "Neutral"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
def load_model():
  model = models.resnet18(pretrained = False)
  model.fc = nn.Linear(model.fc.in_features, len(classes))
  model.load_state_dict(
      torch.load("emotion_resnet18.pth", map_location = device)
  )
  model.to(device)
  model.eval()
  return model

model = load_model()

# Transform image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean = [0.485, 0.456, 0.406],
        std = [0.229, 0.224, 0.225]
    )
])

# Interface
st.title("Facial Emotion Recognition Demo")
st.write("Upload an image of a human face and the model willl predict the emotion")

uploaded_file = st.file_uploader("Choose an image", type = ["jpg", "jpeg", "png"])

if uploaded_file is not None:
  image = Image.open(uploaded_file).convert("RGB")
  st.image(image, caption = "Uploaded Image", use_column_width = True)
  input_tensor = transform(image).unsqueeze(0).to(device)

  with torch.no_grad():
    outputs = model(input_tensor)
    probs = torch.softmax(outputs, dim = 1)
    pred_idx = torch.argmax(probs).item()

  st.markdown("Prediction")
  st.write(f"Predicted Emotion: {classes[pred_idx]}")

  st.markdown("Probability")
  for i, cls in enumerate(classes):
    st.write(f"{cls}: {probs[0][i].item() * 100:.2f}%")
