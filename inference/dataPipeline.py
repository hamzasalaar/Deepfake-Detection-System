from inference.runVit import test_vit
from inference.runMantrant import test_mantrant
from inference.runXception import test_xception

def analyze(image_path):
    print("\n---- AI-GENERATED DETECTION ----")
    test_vit(image_path)

    print("\n---- TAMPERING DETECTION ----")
    test_mantrant(image_path)

    print("\n---- FACE DEEPFAKE DETECTION ----")
    test_xception(image_path)
