import sys
from pathlib import Path

from .dataset import RecDataset

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    data_dir = PROJECT_ROOT / "data" / "processed" / "{thedataset}"

    data_file = data_dir / "changeme.inter"

    if not data_file.exists():
        print(f"\nError: Data file not found: {data_file}")
        print("Please prepare the data first or download from Google Drive.")
        print("See README.md for instructions.")
        sys.exit(1)

    print(f"\nLoading dataset from: {data_file}")
    dataset = RecDataset(Path(data_file))
    print(dataset)

    stats = dataset.get_stats()
    print(f"\nDataset statistics:")
    print(f"  Users: {stats['n_users']}")
    print(f"  Items: {stats['n_items']}")
    print(f"  Interactions: {stats['n_interactions']}")
    print(f"  Train users: {stats['n_train_users']}")
    print(f"  Train interactions: {stats['n_train_interactions']}")
    print(f"  Density: {stats['density']:.6f}")
