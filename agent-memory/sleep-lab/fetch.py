"""Fetch the pinned model from Hugging Face once, verifying every file before use."""
import hashlib
from pathlib import Path
import shutil
import urllib.request
import time

BASE = 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/'
EXPECTED = {
    'config.json': '8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a',
    'generation_config.json': '87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013',
    'model.safetensors': '5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c',
    'special_tokens_map.json': '2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52',
    'tokenizer.json': '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
    'tokenizer_config.json': '4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df'
}


def check(path, sha):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'Unexpected digest on {path}. Inspect before retrying.')


def fetch(root):
    root.mkdir(exist_ok=True)
    for name, sha in EXPECTED.items():
        path = root / name
        if path.is_file():
            check(path, sha)
            continue
        temp = root / (name + '.partial')
        print('Downloading', name, flush=True)
        for trial in range(3):
            try:
                with urllib.request.urlopen(BASE+name, timeout=180) as res, temp.open('wb') as f:
                    shutil.copyfileobj(res, f)
                check(temp, sha)
                temp.replace(path)
                break
            except (OSError, ValueError):
                temp.unlink(missing_ok=True)
                if trial == 2:
                    raise
                time.sleep(3*2**trial)
    print('All six model files verified.')


if __name__ == '__main__':
    fetch(Path('weights'))
