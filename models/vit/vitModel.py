import torch
import timm

class ViTDetector:
    def __init__(self, weight_path="models/vit/vitWeights.py"):
        self.model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2)
        self.model.load_state_dict(torch.load(weight_path, map_location='cpu'))
        self.model.eval()

    def predict(self, img_tensor):
        with torch.no_grad():
            output = self.model(img_tensor)
            return torch.softmax(output, dim=1)