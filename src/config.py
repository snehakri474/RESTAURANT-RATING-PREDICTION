"""Central configuration for paths, constants, and rating thresholds."""

from pathlib import Path

# Base project directory: restaurant-rating-prediction/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RAW_DATA_PATH = DATASET_DIR / "restaurant_data.csv"
CLEANED_DATA_PATH = OUTPUTS_DIR / "cleaned_restaurants.csv"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
TRAIN_TEST_SPLIT_PATH = MODELS_DIR / "train_test_data.pkl"

# Reproducible random state across all experiments
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Consistent rating thresholds used throughout classification & dashboard:
# - Low Rated:     rating < 3.5   (1.8 to 3.4)
# - Average Rated: 3.5 <= rating < 4.0 (3.5 to 3.9)
# - Highly Rated:  rating >= 4.0  (4.0 to 4.9)
LOW_RATING_MAX = 3.5
HIGH_RATING_MIN = 4.0
RATING_CLASSES = ["Low Rated", "Average Rated", "Highly Rated"]


def classify_rating(rating: float) -> str:
    """Convert numerical restaurant rating into one of three ordered categories."""
    if rating < LOW_RATING_MAX:
        return "Low Rated"
    if rating < HIGH_RATING_MIN:
        return "Average Rated"
    return "Highly Rated"
