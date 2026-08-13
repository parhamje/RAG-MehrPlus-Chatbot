import os
from sentence_transformers import SentenceTransformer

# Configuration
MODEL_NAME = "intfloat/multilingual-e5-base"
LOCAL_MODEL_PATH = "./models/multilingual-e5-base"

def download_model():
    print(f"⏳ Downloading '{MODEL_NAME}' to '{LOCAL_MODEL_PATH}'...")
    
    if not os.path.exists(LOCAL_MODEL_PATH):
        os.makedirs(LOCAL_MODEL_PATH)
    
    # Download and save
    model = SentenceTransformer(MODEL_NAME)
    model.save(LOCAL_MODEL_PATH)
    
    print(f"✅ Model saved successfully to: {os.path.abspath(LOCAL_MODEL_PATH)}")
    print("Now the application will use this local version instead of connecting to the internet.")

if __name__ == "__main__":
    download_model()
