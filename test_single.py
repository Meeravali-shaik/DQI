from src.data_loader import DataLoader
from src.meta_features import MetaFeatureExtractor
from src.benchmark_models import Benchmarker
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
loader = DataLoader()
extractor = MetaFeatureExtractor()
benchmarker = Benchmarker()

print("Fetching Adult...")
X, y, name, info = loader.fetch_dataset("Adult", 1590)
if X is not None:
    print("Extracting meta-features...")
    m = extractor.extract(X, y, name, info)
    print("Benchmarking...")
    b = benchmarker.benchmark(X, y, name)
    record = {**m, **b}
    df = pd.DataFrame([record])
    df.to_csv("data/test_single.csv", index=False)
    print("Done! Saved to data/test_single.csv")
else:
    print("Fetch failed")
