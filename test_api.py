import unittest,base64,io
from unittest.mock import patch
from PIL import Image
import numpy as np
import app

def sample(fmt='PNG',offset=0):
    with np.load('data/internal.npz') as data:
        i=np.flatnonzero(data['split']=='test')[offset]
        image=Image.fromarray(data['x'][i])
    buf=io.BytesIO()
    image.save(buf,format=fmt)
    return {'image':base64.b64encode(buf.getvalue()).decode()}

class Service(unittest.TestCase):
    client=app.app.test_client()
    def post(self,body):
        return self.client.post('/predict',json=body)
    def test_png(self):
        r=self.post(sample())
        self.assertEqual(r.status_code,200)
        self.assertTrue(0<=r.json['pneumonia_score']<=1)
        self.assertEqual(r.json['label'],app.cfg['classes'][int(r.json['pneumonia_score']>=.5)])
        self.assertIn('Not for clinical use',r.json['warning'])
    def test_both_outputs(self):
        labels={self.post(sample(offset=i)).json['label'] for i in range(2)}
        self.assertEqual(labels,set(app.cfg['classes']))
    def test_jpeg(self):
        self.assertEqual(self.post(sample('JPEG')).status_code,200)
    def test_unsupported_gif(self):
        buf=io.BytesIO()
        Image.new('L',(32,32),128).save(buf,format='GIF')
        payload={'image':base64.b64encode(buf.getvalue()).decode('ascii')}
        with patch.object(app,'session') as model:
            response=self.post(payload)
            self.assertEqual(response.status_code,400)
            self.assertIn('error',response.get_json())
            model.run.assert_not_called()

    def test_pixel_limit(self):
        with patch.object(app,'session') as model:
            model.run.return_value=[np.array([[1.,0.]],dtype=np.float32)]
            for width,status in [(4000,200),(4001,400)]:
                with self.subTest(width=width):
                    buf=io.BytesIO()
                    Image.new('L',(width,4000),128).save(buf,format='PNG')
                    payload={'image':base64.b64encode(buf.getvalue()).decode('ascii')}
                    self.assertLess(len(app.app.json.dumps(payload)),app.app.config['MAX_CONTENT_LENGTH'])
                    response=self.post(payload)
                    self.assertEqual(response.status_code,status)
                    if status==400:
                        self.assertIn('error',response.get_json())
                    else:
                        model.run.assert_called_once()
            model.run.assert_called_once()

    def test_schema(self):
        for body in [{},[],{'image':None},{'image':4},{'image':'a','x':1}]:
            with self.subTest(body=body):
                self.assertEqual(self.post(body).status_code,400)
    def test_corrupt(self):
        for text in ['','%%','YWJj']:
            self.assertEqual(self.post({'image':text}).status_code,400)
    def test_media_type(self):
        self.assertEqual(self.client.post('/predict',data='{}').status_code,415)
    def test_malformed_json(self):
        self.assertEqual(self.client.post('/predict',data='{',content_type='application/json').status_code,400)
    def test_limit(self):
        self.assertEqual(self.post({'image':'A'*8388608}).status_code,413)
    def test_method(self):
        self.assertEqual(self.client.get('/predict').status_code,405)
    def test_runtime_error(self):
        with patch.object(app,'session') as model:
            model.run.side_effect=RuntimeError('internal')
            r=self.post(sample())
            self.assertEqual(r.status_code,500)
            self.assertNotIn('internal',r.json['error'])
if __name__=='__main__': unittest.main(verbosity=2)

