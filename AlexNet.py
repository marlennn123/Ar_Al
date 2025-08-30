from fastapi import FastAPI,UploadFile, File
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import uvicorn
import json

alex = FastAPI(title='AlexNet')


class AlexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fl = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 50 * 50, 64),
            nn.ReLU(),
            nn.Linear(64, 208)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fl(x)
        return x



model = AlexNet()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.load_state_dict(torch.load('alex.pth', map_location=device))
model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
])

with open('fruits_classes.json', 'r', encoding='utf-8') as f:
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
    uvicorn.run(alex, host='127.0.0.1', port=8001)











