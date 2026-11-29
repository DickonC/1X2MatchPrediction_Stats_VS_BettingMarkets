"""Run both Step 3 scripts."""

from step3_baselines import main as baselines
from step3_knn import main as knn


if __name__ == "__main__":
    baselines()
    knn()
