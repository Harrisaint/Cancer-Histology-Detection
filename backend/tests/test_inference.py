"""Dependency-light regressions: python -m unittest discover -s backend/tests -v."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import classify, load_threshold, sample_path, decode_image, prepare_image, MAX_BYTES


def png(size=(64, 64), mode='RGB'):
    b = io.BytesIO()
    Image.new(mode, size).save(b, format='PNG')
    return b.getvalue()


class InferenceTests(unittest.TestCase):
    def test_saved_threshold_and_boundary(self):
        t = load_threshold()
        self.assertAlmostEqual(t, .55)
        for p, label, score in [(.2, 'benign', .8), (.52, 'benign', .48), (t, 'benign', 1-t), (.56, 'malignant', .56)]:
            result = classify(p, t)
            self.assertEqual(result['predictedLabel'], label)
            self.assertAlmostEqual(result['confidence'], score)
            self.assertEqual(result['malignantProbability'], p)

    def test_invalid_probabilities(self):
        for value in [float('nan'), float('inf'), -1, 1.1]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                classify(value, .55)

    def test_invalid_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'threshold.txt'
            for value in ['nan', '-1', '2', 'bad']:
                path.write_text('Optimal threshold: ' + value)
                with self.assertRaises(ValueError):
                    load_threshold(path)

    def test_sample_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'benign').mkdir()
            (root / 'benign' / 'valid.png').write_bytes(png())
            self.assertEqual(sample_path(root, 'benign', 'valid.png').name, 'valid.png')
            for category, name in [('..', 'secret.png'), ('benign', '../secret.png'), ('benign', '..\\secret.png'), ('benign', 'C:secret.png'), ('benign', 'missing.png')]:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    sample_path(root, category, name)

    def test_image_validation(self):
        gif = io.BytesIO()
        Image.new('RGB', (64, 64)).save(gif, format='GIF')
        for data in [b'', b'not an image', png((1, 64)), png((8193, 32)), png()[:40], gif.getvalue(), b'x' * (MAX_BYTES + 1)]:
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                decode_image(data)

    def test_rgb_preprocessing(self):
        for mode in ['RGB', 'RGBA', 'L']:
            image = decode_image(png(mode=mode))
            self.assertEqual(image.mode, 'RGB')
            raw, batch = prepare_image(image)
            self.assertEqual(batch.shape, (1, 224, 224, 3))
            self.assertEqual(batch.dtype, np.float32)
            np.testing.assert_allclose(batch, np.expand_dims(raw / 127.5 - 1, 0))
            self.assertGreaterEqual(batch.min(), -1)
            self.assertLessEqual(batch.max(), 1)


if __name__ == '__main__':
    unittest.main()
