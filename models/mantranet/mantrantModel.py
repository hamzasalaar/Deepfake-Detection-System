import torch
from torch import nn

class ManTraNet(nn.Module):
    def __init__(self):
        super().__init__()
        # full model is large; we load pre-trained .pth file
        self.model = torch.load("models/mantrant/mantrantWeights.pth", map_location="cpu")
        self.model.eval()

    def localize(self, img_tensor):
        with torch.no_grad():
            return self.model(img_tensor)
