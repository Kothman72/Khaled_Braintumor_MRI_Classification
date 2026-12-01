import tempfile
from pathlib import Path

KERNEL_SLUG = "kothman72yahoocom/khaled-braintumor-mri-classification"
OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_FILENAME = "best_brain_tumor_model.keras"
MODEL_PATH = OUTPUT_DIR / MODEL_FILENAME


def get_model_path() -> Path:
    """Return the local model, downloading it from the Kaggle notebook output once."""
    if MODEL_PATH.is_file():
        return MODEL_PATH

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except (Exception, SystemExit) as exc:
        raise RuntimeError(
            "Kaggle authentication failed. Set KAGGLE_API_TOKEN in .env or save "
            "your credentials in the .kaggle folder of your user profile."
        ) from exc

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Download into a temporary folder so an interrupted run never leaves a partial model.
    with tempfile.TemporaryDirectory(dir=OUTPUT_DIR) as directory:
        api.kernels_output(
            KERNEL_SLUG,
            path=directory,
            file_pattern=rf"(^|/){MODEL_FILENAME.replace('.', r'\.')}$",
        )
        matches = [m for m in Path(directory).rglob(MODEL_FILENAME) if m.is_file()]
        if len(matches) != 1 or matches[0].stat().st_size == 0:
            raise FileNotFoundError(
                f"Expected {MODEL_FILENAME} in the output of {KERNEL_SLUG}. "
                "Check the notebook's latest saved run."
            )
        matches[0].replace(MODEL_PATH)
    return MODEL_PATH
