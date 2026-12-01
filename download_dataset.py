"""
Downloads the public RealFakeNews dataset from Hugging Face.
Dataset: adithya7943/RealFakeNews
Expected columns: text, label (REAL / FAKE)
"""
import os
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEST = os.path.join(DATA_DIR, "RealFakeNews.csv")
URL = "https://huggingface.co/datasets/adithya7943/RealFakeNews/resolve/main/RealFakeNews.csv"

os.makedirs(DATA_DIR, exist_ok=True)

if os.path.exists(DEST) and os.path.getsize(DEST) > 0:
    print(f"Dataset already exists: {DEST}")
    print("Delete this file and run again if you want to download a fresh copy.")
else:
    print("Downloading RealFakeNews dataset (~118 MB). This may take a few minutes...")
    try:
        request = urllib.request.Request(URL, headers={"User-Agent": "FakeNewsDetectionEducationalProject/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, open(DEST, "wb") as output:
            total = response.headers.get("Content-Length")
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"\rDownloaded {downloaded / int(total) * 100:.1f}%", end="")
        print(f"\nDataset saved to: {DEST}")
    except Exception as exc:
        if os.path.exists(DEST):
            os.remove(DEST)
        raise SystemExit(
            f"\nDownload failed: {exc}\n"
            "Check your internet connection and try again. You can also download "
            "RealFakeNews.csv manually from the dataset source linked in README.md "
            "and place it inside the data/ folder."
        )
