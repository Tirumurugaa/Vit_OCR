import torch
import torch.nn as nn
import torchvision.transforms as transforms
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import sys
import cv2
import numpy as np
from inference import get_model

# --- 0. COMPATIBILITY PATCHES (From your notebook) ---
if not hasattr(np, 'float'):
    np.float = float

import timm.models.vision_transformer
original_block_init = timm.models.vision_transformer.Block.__init__
def patched_init(self, *args, **kwargs):
    kwargs.pop('qk_scale', None)
    return original_block_init(self, *args, **kwargs)
timm.models.vision_transformer.Block.__init__ = patched_init

# Ensure the local 'mae' folder is accessible
sys.path.append("./mae")
import models_mae

# --- 1. APP SETUP ---
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all origins for testing; narrow to http://127.0.0.1:5500 later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. MODEL DEFINITION ---
class MAE_OCR(nn.Module):
    def __init__(self, mae_model, num_classes):
        super().__init__()
        self.encoder = mae_model
        self.lstm = nn.LSTM(768, 256, bidirectional=True, num_layers=2, batch_first=True, dropout=0.2)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.encoder.forward_encoder(x, mask_ratio=0)[0] 
        x = x[:, 1:, :] # Remove CLS token
        x, _ = self.lstm(x) 
        x = self.classifier(x) 
        return x.permute(1, 0, 2) # [Time, Batch, Classes]

# --- 3. CHARACTER MAPPING & GLOBALS ---
vowels = ['அ','ஆ','இ','ஈ','உ','ஊ','எ','ஏ','ஐ','ஒ','ஓ','ஔ']
consonants = ['க','ங','ச','ஞ','ட','ண','த','ந','ப','ம','ய','ர','ல','வ','ழ','ள','ற','ன']
markers = ['ா','ி','ீ','ு','ூ','ெ','ே','ை','ொ','ோ','ௌ','்']
special = ['ஃ']
numbers = list("0123456789")
punct = ['.',',','?','!','-','(',')']
chars = vowels + consonants + markers + special + numbers + punct + [' ' ]
idx_to_char = {i+1: c for i, c in enumerate(chars)}
num_classes = len(chars) + 1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 4. INITIALIZE MODELS ---
# Load Roboflow Word Detection
CLIENT = get_model(model_id="ocr-dicdu/2", api_key="WspXLCoofbhQ5noRzasV")

# Load MAE OCR Model
mae_backbone = models_mae.mae_vit_base_patch16()
model = MAE_OCR(mae_backbone, num_classes).to(DEVICE)

checkpoint = torch.load("final_model_phase22.pth", map_location=DEVICE)
state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
model.load_state_dict(state_dict)
model.eval()

# --- 5. HELPERS ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def indices_to_text(indices):
    text, prev = "", -1
    for i in indices:
        if i != prev and i != 0:
            text += idx_to_char.get(i, "")
        prev = i
    return text

# --- 6. PREDICTION ENDPOINT ---
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # A. Load Image
    image_bytes = await file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # B. Segment Paragraph into Words
    results = CLIENT.infer(image)
    predictions = results[0].predictions
    
    # C. Sort Words in Reading Order
    predictions.sort(key=lambda p: (p.y - p.height / 2))
    lines = []
    if predictions:
        current_line = [predictions[0]]
        for i in range(1, len(predictions)):
            prev, curr = predictions[i-1], predictions[i]
            # Grouping words into lines based on vertical center distance
            if abs(curr.y - prev.y) < (prev.height * 0.5):
                current_line.append(curr)
            else:
                current_line.sort(key=lambda p: p.x) # Sort current line Left-to-Right
                lines.append(current_line)
                current_line = [curr]
        current_line.sort(key=lambda p: p.x)
        lines.append(current_line)

    sorted_words = [word for line in lines for word in line]

    # D. Recognize each Word
    final_paragraph_text = []
    
    for pred in sorted_words:
        # Calculate crop coordinates
        x = int(pred.x - pred.width / 2)
        y = int(pred.y - pred.height / 2)
        w = int(pred.width)
        h = int(pred.height)
        
        # Crop and Preprocess
        word_crop = image[max(0,y):y+h, max(0,x):x+w]
        if word_crop.size == 0: continue
            
        word_img = Image.fromarray(cv2.cvtColor(word_crop, cv2.COLOR_BGR2RGB))
        img_tensor = transform(word_img).unsqueeze(0).to(DEVICE)
        
        # MAE Inference
        with torch.no_grad():
            logits = model(img_tensor)
            preds = torch.argmax(logits, dim=2).permute(1, 0).cpu().numpy()[0]
            word_text = indices_to_text(preds)
            final_paragraph_text.append(word_text)

    # E. Final Output
    full_content = " ".join(final_paragraph_text)
    print(f"Final Recognition: {full_content}")
    
    return {"prediction": full_content}