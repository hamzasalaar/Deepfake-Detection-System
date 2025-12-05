from models.vit.vitModel import ViTDetector
from utils.preprocess import preprocess_image

def test_vit(image_path):
    model = ViTDetector()
    img = preprocess_image(image_path)
    result = model.predict(img)
    print("AI-generated probability:", result[0][1].item())
