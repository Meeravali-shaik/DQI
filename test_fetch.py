from src.data_loader import DataLoader
import logging

logging.basicConfig(level=logging.INFO)
loader = DataLoader()
X, y, name, info = loader.fetch_dataset("Adult", 1590)
print(f"Name: {name}")
if X is not None:
    print(f"Shape: {X.shape}")
    print(f"Info: {info}")
else:
    print("Fetch failed")
