"""Package the current source and submission materials without publishing them."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {
    '.gitignore', 'README.md', 'README.en.md', 'ANNOTATION.md', 'ANNOTATION.en.md',
    'RELATED_WORK.md', 'RELATED_WORK.en.md', 'LINKREVIEW.md', 'LINKREVIEW.en.md',
    'IMPLEMENTATION_STATUS.md', 'pyproject.toml',
}
TOP_DIRS = {'src', 'tests', 'configs', 'notebooks', 'docs', 'reports', 'paper', 'slides', 'tools'}
EXCLUDED_DIRS = {'.git', '.venv', 'venv', '__pycache__', '.pytest_cache', '.ipynb_checkpoints', 'build', 'dist'}
ALLOWED_SUFFIXES = {'.py', '.md', '.toml', '.yaml', '.yml', '.json', '.ipynb', '.tex', '.bib', '.sty', '.pdf', '.png', '.svg'}

def collect_files():
    for path in sorted(ROOT.rglob('*')):
        rel = path.relative_to(ROOT)
        if path.is_symlink() or not path.is_file():
            continue
        if any(p in EXCLUDED_DIRS or p.endswith('.egg-info') for p in rel.parts):
            continue
        if len(rel.parts) == 1:
            if rel.name not in TOP_FILES:
                continue
        elif rel.parts[0] not in TOP_DIRS or path.suffix not in ALLOWED_SUFFIXES:
            continue
        yield path, rel.as_posix()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT.parent/'adaptive-mid-github-ready.zip')
    args = parser.parse_args()
    output = args.output.resolve()
    files = list(collect_files())
    if output == ROOT or ROOT in output.parents:
        parser.error('Choose an output outside the repository to avoid packaging generated bundles.')
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            data = path.read_bytes()
            archive.writestr('prak_rwlqa/'+name, data)
            records.append({'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        manifest = {
            'schema_version': 1,
            'kind': 'working_tree_submission_bundle',
            'publication_performed': False,
            'results_source': 'author_provided_summary; raw run artifacts pending',
            'paper_and_slides_status': 'Russian and English papers; separate one-slide and three-slide talks; see docs/M1P_SUBMISSION.md',
            'files': records,
        }
        archive.writestr('prak_rwlqa/SUBMISSION_MANIFEST.json', json.dumps(manifest, indent=2)+'\n')
    print(f'{output}: {len(records)} files, {output.stat().st_size} bytes')

if __name__ == '__main__':
    main()
