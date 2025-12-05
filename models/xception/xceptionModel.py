import torch
from torch import nn
from torchvision import models

class XceptionDeepfake:
    def __init__(self, weight_path="models/xception/xceptionWeights.pth"):
        self.model = torch.hub.load("rwightman/gen-efficientnet-pytorch", "efficientnet_b4", pretrained=False)
        self.model.classifier = nn.Linear(self.model.classifier.in_features, 2)
        self.model.load_state_dict(torch.load(weight_path, map_location="cpu"))
        self.model.eval()

    def predict(self, img_tensor):
        with torch.no_grad():
            out = self.model(img_tensor)
            return torch.softmax(out, dim=1)
