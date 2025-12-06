import cv2
import torch
from PIL import Image
from torchvision import transforms

# Preprocessing steps used in training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)

def extract_frames(video_path, max_frames=10):
    frames = []
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(total // max_frames, 1)

    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(transform(Image.fromarray(frame_rgb)))
        i += 1

    cap.release()
    return torch.stack(frames)
