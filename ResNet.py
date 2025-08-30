from fastapi import FastAPI,UploadFile, File
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import uvicorn
import json
from torchvision import models

resnet = FastAPI(title='ResNet')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

for param in model.parameters():
  param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 208)


model.load_state_dict(torch.load('.pth', map_location=device))
model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor,
])

with open('.json', 'r', encoding='utf-8') as f:
    CLASS_NAMES = json.load(f)

@alex.post('/predict')
async def create_predict(file: UploadFile=File(...)):
    try:
        image = await file.read()
        open_image = Image.open(io.BytesIO(image))
        image_to_tensor = transform(open_image).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(image_to_tensor)
            predict_id = int(torch.argmax(y_pred, dim=1).item())
            predicted = CLASS_NAMES[predict_id]

            return {'predicted': predicted}
    except Exception as e:
        return {'errors': str(e)}

if __name__ == '__main__':
    uvicorn.run(resnet, host='127.0.0.1', port=8003)











