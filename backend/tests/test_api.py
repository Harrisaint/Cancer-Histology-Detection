import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image

AVAILABLE = all(importlib.util.find_spec(m) for m in ('tensorflow', 'fastapi', 'httpx', 'multipart'))

@unittest.skipUnless(AVAILABLE, 'Requires TensorFlow, FastAPI, httpx and python-multipart')
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        os.environ['MONITORING_DB'] = str(Path(cls.temp.name) / 'test.db')
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import backend_app
        from fastapi.testclient import TestClient
        cls.api = backend_app
        cls.client = TestClient(backend_app.app, raise_server_exceptions=False)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        os.environ.pop('MONITORING_DB', None)

    def image(self):
        b = io.BytesIO()
        Image.new('RGB', (64, 64)).save(b, 'PNG')
        return {'image': ('input.png', b.getvalue(), 'image/png')}

    def test_prediction_contract_and_stats(self):
        with patch.object(self.api, 'model') as model, patch.object(self.api, 'threshold', .55):
            model.predict.return_value = np.array([[.52]])
            result = self.client.post('/api/predict', files=self.image())
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['predictedLabel'], 'benign')
        self.assertAlmostEqual(result.json()['confidence'], .48)
        self.assertTrue(result.json()['input_flagged_as_outlier'])
        self.assertGreaterEqual(self.client.get('/stats').json()['total_requests'], 1)

    def test_validation(self):
        with patch.object(self.api, 'model'), patch.object(self.api, 'threshold', .55):
            for fields in [{}, {'category': '..', 'filename': 'secret.png'}]:
                self.assertEqual(self.client.post('/api/predict', data=fields).status_code, 400)
            self.assertEqual(self.client.post('/api/predict', files={'image': ('x.gif', b'GIF', 'image/gif')}).status_code, 415)
            self.assertEqual(self.client.post('/api/predict', files={'image': ('x.png', b'bad', 'image/png')}).status_code, 400)
            self.assertEqual(self.client.post('/api/predict', files={'image': ('x.png', b'x' * (8 * 1024 * 1024 + 1), 'image/png')}).status_code, 413)

    def test_unready(self):
        with patch.object(self.api, 'model', None):
            self.assertEqual(self.client.get('/health').status_code, 503)
            self.assertEqual(self.client.post('/api/predict', files=self.image()).status_code, 503)

    def test_sanitized_inference_error(self):
        with patch.object(self.api, 'model') as model, patch.object(self.api, 'threshold', .55):
            model.predict.side_effect = ValueError('/private/model/path')
            result = self.client.post('/api/predict', files=self.image())
        self.assertEqual(result.status_code, 500)
        self.assertNotIn('private', result.text)

    def test_real_saved_model_loads(self):
        self.assertIsNotNone(self.api.model, 'Saved model failed to load or warm up')
        self.assertEqual(self.client.get('/health').status_code, 200)

    def test_real_sample_and_upload_match_direct_inference(self):
        from inference import decode_image, prepare_image, classify
        self.assertIsNotNone(self.api.model)
        for category in ('benign', 'malignant'):
            sample = sorted((Path(self.api.holdout_dir) / category).glob('*.png'))[0]
            contents = sample.read_bytes()
            _, tensor = prepare_image(decode_image(contents))
            direct = classify(self.api.model.predict(tensor, verbose=0)[0][0], self.api.threshold)
            selected = self.client.post('/api/predict', data={'filename': sample.name, 'category': category})
            uploaded = self.client.post('/api/predict', files={'image': (sample.name, contents, 'image/png')})
            for response in (selected, uploaded):
                self.assertEqual(response.status_code, 200)
                for key in ('confidence', 'malignantProbability', 'decisionThreshold'):
                    self.assertAlmostEqual(response.json()[key], direct[key], places=6)
                self.assertEqual(response.json()['predictedLabel'], direct['predictedLabel'])
            self.assertEqual(selected.json()['actualLabel'], category)
            self.assertEqual(uploaded.json()['actualLabel'], 'uploaded')
        jpeg = io.BytesIO()
        Image.open(sample).convert('RGB').save(jpeg, 'JPEG')
        response = self.client.post('/api/predict', files={'image': ('sample.jpg', jpeg.getvalue(), 'image/jpeg')})
        self.assertEqual(response.status_code, 200)
