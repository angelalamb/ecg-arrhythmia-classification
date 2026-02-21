import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.visualization.report_generator import generate_report


def main():
    if len(sys.argv) < 2:
        logger.error("Usage: python scripts/generate_figures.py outputs/train_TIMESTAMP/")
        logger.error("Example: python scripts/generate_figures.py outputs/train_20260221_143052/")
        sys.exit(1)

    output_dir = Path(sys.argv[1])

    if not output_dir.exists():
        logger.error(f"Directory not found: {output_dir}")
        sys.exit(1)

    # Check required files exist
    required_files = ['test_results.json', 'training_history.json']
    missing = [f for f in required_files if not (output_dir / f).exists()]

    if missing:
        logger.error(f"Missing required files: {missing}")
        sys.exit(1)
    
    # Generate report
    generate_report(output_dir)


if __name__ == "__main__":
    main()