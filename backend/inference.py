from pathlib import Path
import io
import warnings
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_SIDE = 8192


def load_threshold(path=BASE / 'optimal_threshold.txt'):
    value = float(Path(path).read_text().splitlines()[0].split(':', 1)[1])
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError('Invalid decision threshold')
    return value


def sample_path(root, category, filename):
    root = Path(root).resolve()
    if category not in ('benign', 'malignant') or not filename or any(c in filename for c in '/\\:') or filename in ('.', '..'):
        raise ValueError('Invalid sample selection')
    path = (root / category / filename).resolve()
    if not path.is_relative_to(root / category) or path.suffix.lower() not in ('.png', '.jpg', '.jpeg') or not path.is_file():
        raise ValueError('Invalid sample selection')
    return path


def decode_image(contents):
    if not contents or len(contents) > MAX_BYTES:
        raise ValueError('Image must be between 1 byte and 8 MiB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as image:
                if image.format not in ('PNG', 'JPEG') or getattr(image, 'n_frames', 1) != 1:
                    raise ValueError('Only single-frame PNG and JPEG images are supported')
                w, h = image.size
                if min(w, h) < 32 or max(w, h) > MAX_SIDE or w * h > MAX_PIXELS:
                    raise ValueError('Image dimensions must be 32–8192 per side and at most 16 million pixels')
                image.verify()
            with Image.open(io.BytesIO(contents)) as image:
                return ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('Invalid or unsafe image') from exc


def prepare_image(image):
    # Training image_dataset_from_directory uses bilinear resizing.
    raw = np.asarray(image.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    return raw, np.expand_dims(raw / 127.5 - 1.0, axis=0)


def classify(probability, threshold):
    p = float(probability)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Invalid model output')
    malignant = p > threshold  # Matches historical threshold optimization.
    return {'predictedLabel': 'malignant' if malignant else 'benign',
            'malignantProbability': p, 'confidence': p if malignant else 1 - p,
            'decisionThreshold': threshold}
