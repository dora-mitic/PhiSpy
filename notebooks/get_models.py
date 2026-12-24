"""Downloads Google's MediaPipe models into models/ (about 60 MB, once).   python notebooks/get_models.py"""
import urllib.request
from pathlib import Path

BASE = 'https://storage.googleapis.com/mediapipe-models/'
FILES = ['face_landmarker/face_landmarker/float16/latest/face_landmarker.task',
         'pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task',
         'hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
         'image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite']

folder = Path(__file__).resolve().parent.parent / 'models'
folder.mkdir(exist_ok=True)
for f in FILES:
    to = folder / f.rsplit('/', 1)[1]
    if not to.exists():
        print('downloading', to.name)
        urllib.request.urlretrieve(BASE + f, to)
print('models ready')
