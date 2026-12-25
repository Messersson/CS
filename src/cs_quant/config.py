from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
DEFAULT_DATA_FILE = DATA_DIR / "sample_prices.csv"
DEFAULT_HORIZON = 14
MAX_HORIZON = 60

