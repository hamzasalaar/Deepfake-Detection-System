from models.mantranet.mantrantModel import ManTraNet
from utils.preprocess import preprocess_image

def test_mantrant(image_path):
    model = ManTraNet()
    img = preprocess_image(image_path)
    mask = model.localize(img)
    print("Manipulation heatmap shape:", mask.shape)
