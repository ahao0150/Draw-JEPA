"""离线检查。只使用仓库自带权重、原创插画和本机依赖。"""
import io
import unittest
from PIL import Image
from app import app
from hd_cases import render
from board import ROOT


class QuickStart(unittest.TestCase):
    def test_samples(self):
        with app.test_client() as client:
            for mode in ('line', 'color', 'photo', 'hd'):
                cases = client.get('/samples', query_string={'mode': mode}).get_json()
                self.assertTrue(cases)
                for example in cases:
                    with client.get('/samples/' + example['id'] + '.png') as response:
                        self.assertEqual(response.status_code, 200)
                        with Image.open(io.BytesIO(response.data)) as image:
                            size = 1024 if mode == 'hd' else 256
                            self.assertEqual(image.size, (size, size))
                            image.verify()

    def test_world(self):
        data = (ROOT / 'data/color/val/001.png').read_bytes()
        with app.test_client() as client:
            response = client.post('/predict?mode=world&budget=5200',
                                   data=data, content_type='image/png')
            self.assertEqual(response.status_code, 200)
            doc = response.get_json()
        self.assertEqual((doc['engine'], doc['size'], len(doc['strokes'])),
                         ('world', 1024, 5200))
        with Image.open(io.BytesIO(render(doc))) as image:
            self.assertEqual(image.size, (1024, 1024))
            self.assertGreater(len(image.convert('RGB').resize((32, 32)).getcolors(1024)), 50)


if __name__ == '__main__':
    unittest.main(verbosity=2)
