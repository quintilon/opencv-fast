"""Regenerate the pre-suppression CNN traces using public, pinned GitHub inputs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parent

def get_input(name, item, cached):
    if cached:
        data = (cached / name).read_bytes()
    else:
        url = 'https://raw.githubusercontent.com/{repo}/{ref}/{path}'.format(**item)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    header = f'blob {len(data)}\0'.encode()
    if hashlib.sha1(header + data).hexdigest() != item['blob']:
        raise ValueError(f'Git blob mismatch for {name}')
    return data

def prepare(data):
    with Image.open(io.BytesIO(data)) as src:
        src = src.convert('RGB')
        ratio = 640 / max(src.size)
        dims = tuple(round(n * ratio) for n in src.size)
        image = Image.new('RGB', (640, 640), (114, 114, 114))
        image.paste(src.resize(dims, Image.Resampling.BILINEAR), tuple((640 - n) // 2 for n in dims))
        return image.tobytes('raw', 'BGR')

def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, help='Optional offline directory of verified files named as in sources.json')
    p.add_argument('--out', type=Path, default=Path('regenerated'))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    sources = json.loads((ROOT / 'sources.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        photos = {}
        for name, spec in sources.items():
            data = get_input(name, spec, args.input_dir)
            if Path(name).suffix in ('.jpg', '.png'):
                photos[Path(name).stem] = prepare(data)
            else:
                (work / name).write_bytes(data)
        # Export visibility is unnecessary for a single executable. Rename only the detector's
        # stock output function so capture.cpp receives the four decoded tensors instead.
        (work / 'facedetection_export.h').write_text('#define FACEDETECTION_EXPORT\n')
        source = work / 'facedetectcnn.cpp'
        snippet = 'std::vector<FaceRect> detection_output('
        text = source.read_text()
        if text.count(snippet) != 1:
            raise ValueError('Unrecognized detector source')
        source.write_text(text.replace(snippet, snippet.replace('detection_output', 'native_output')))
        subprocess.run(['g++', '-std=c++17', '-O3', '-ffp-contract=off', '-I.', 'facedetectcnn.cpp',
                        'facedetectcnn-model.cpp', 'facedetectcnn-data.cpp', str(ROOT / 'capture.cpp'),
                        '-o', 'capture'], cwd=work, check=True)
        for stem, bgr in photos.items():
            data = subprocess.run([str(work/'capture')], input=bgr, capture_output=True, check=True).stdout
            reader = csv.DictReader(io.StringIO(data.decode('ascii')))
            if reader.fieldnames != ['x', 'y', 'w', 'h', 'score']:
                raise ValueError('Unexpected trace schema')
            rows = list(reader)
            if len(rows) != 8400 or any(not (0 <= float(r['score']) <= 1) for r in rows):
                raise ValueError('Invalid trace for ' + stem)
            path = args.out / (stem + '.csv')
            path.write_bytes(data)
            print(hashlib.sha256(data).hexdigest(), path.name)

if __name__ == '__main__':
    run()
