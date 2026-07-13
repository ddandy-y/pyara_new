"""Central configuration for PyAra inference and training utilities."""

from pathlib import Path
import torch


class CFG:
    """Project configuration.

    The current pipeline uses MFCC features and MFCCModel for binary
    real/fake speech classification.
    """

    # Reproducibility
    seed = 101

    # Audio parameters
    SAMPLE_RATE = 16000
    mels = 80
    width = 300

    # Model parameters
    model_name = "MFCCModel"
    num_classes = 2
    classes = [0, 1]

    # Training defaults
    train_bs = 16
    valid_bs = 16

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths
    PACKAGE_ROOT = Path(__file__).resolve().parent
    PROJECT_ROOT = PACKAGE_ROOT.parent

    MODEL_DIR = PACKAGE_ROOT / "Model"
    DEFAULT_WEIGHTS = MODEL_DIR / "Model_weights.bin"

    RUNS_DIR = PROJECT_ROOT / "runs"
    TRAINING_RUNS_DIR = PROJECT_ROOT / "training_runs"

    # Dataset metadata defaults
    METADATA_FILE = PROJECT_ROOT / "metadata.tsv"
    METADATA_SPLIT_FILE = PROJECT_ROOT / "metadata_split.tsv"
