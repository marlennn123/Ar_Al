from fastapi import FastAPI,UploadFile, File
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import uvicorn
import json

vgg = FastAPI(title='VGG')

class VGG(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),


        )

        self.block2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 25 * 25, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 208),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x



model = VGG()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.load_state_dict(torch.load('.pth', map_location=device))
model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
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
    uvicorn.run(vgg, host='127.0.0.1', port=8002)











