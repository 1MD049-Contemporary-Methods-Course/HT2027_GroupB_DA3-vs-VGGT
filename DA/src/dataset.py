"""One fixed input set for every model."""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'Depth-Anything-3'
VIDEO = REPO / 'IMG_8592.mp4'
OLD = REPO / 'task3_e123'
DATA = ROOT / 'dataset'
EXTRA = ROOT / 'dataset'
RESULTS = ROOT / 'results'
M = json.loads((DATA/'manifest.json').read_text())
SIZE = np.array([M['frames'][0]['width'], M['frames'][0]['height']])
COMMON = M['common_frames']
ANNOT = EXTRA/'annotations.json'
GROUPS = {len(v):v for v in M['experiments'].values()}

def source(name):
    return (DATA if name.startswith('frames/') else EXTRA)/name

def names(n):
    if n in GROUPS:
        return GROUPS[n]
    if n == 40:
        return json.loads((EXTRA/'40.json').read_text())['frames']
    raise ValueError('Choose 5, 10, 20 or 40 frames.')

def prepare(extra=False):
    if extra and (M['video_name'] != VIDEO.name or not VIDEO.exists()):
        raise ValueError('The video is missing or does not match the manifest.')
    for count in (5,10,20):
        if not set(COMMON)<=set(names(count))<=set(names(20)) or len(set(names(count)))!=count:
            raise ValueError('The shared frame sets are inconsistent.')
    for name in names(20):
        im = cv2.imread(str(source(name)))
        if im is None or tuple(im.shape[1::-1]) != tuple(SIZE):
            raise ValueError(name)
    if extra and not (EXTRA/'40.json').exists():
        table = {r['source_frame']:r['name'] for r in M['frames']}
        while len(table)<40:
            seq=sorted(table)
            j=int(np.argmax(np.diff(seq)))
            k=(seq[j]+seq[j+1])//2
            if k in table: raise ValueError('Too few frames.')
            table[k]=f'extra/{k:05}.jpg'
        (EXTRA/'extra').mkdir(exist_ok=True)
        cap=cv2.VideoCapture(str(VIDEO))
        try:
            for i in range(max(table)+1):
                ok,im=cap.read()
                if not ok: raise ValueError(i)
                if i in table and table[i].startswith('extra/'):
                    if not cv2.imwrite(str(source(table[i])),im): raise IOError(i)
        finally:
            cap.release()
        (EXTRA/'40.json').write_text(json.dumps(dict(frames=[table[k] for k in sorted(table)],indices=sorted(table)),indent=2))
    if extra:
        assert len(set(names(40)))==40 and set(names(20))<=set(names(40))
        assert all(source(f).is_file() for f in names(40))
    return {k:len(names(k)) for k in ([5,10,20,40] if extra else [5,10,20])}
