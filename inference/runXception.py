from utils.preprocess import preprocess_face
from models.xception.xceptionModel import XceptionDeepfake

def test_xception(image_path):
    model = XceptionDeepfake()
    face_tensor = preprocess_face(image_path)
    result = model.predict(face_tensor)
    print("Deepfake face probability:", result[0][1].item())
