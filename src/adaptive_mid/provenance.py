"""Artifact integrity, append-only attempts, and restart-safe shards."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

def canonical_bytes(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()

def digest(data: Any) -> str:
    return hashlib.sha256(canonical_bytes(data)).hexdigest()

def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def atomic_bytes(path: str | Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
        temp = f.name
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def atomic_json(path: str | Path, data: Any) -> None:
    atomic_bytes(path, canonical_bytes(data))

def verified_json(path: str | Path, expected_hash: str) -> Any:
    if sha256(path) != expected_hash:
        raise ValueError('Artifact checksum mismatch')
    return json.loads(Path(path).read_text())

class ArtifactStore:
    """Manifest-bound JSON shards. Any incompatible shard fails closed."""
    def __init__(self, root: str | Path, manifest: dict):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        self.manifest_hash = digest(manifest)
        path = self.root / 'manifest.json'
        if path.exists():
            previous = json.loads(path.read_text())
            if digest(previous) != self.manifest_hash:
                raise ValueError('Manifest mismatch; use a new run directory')
        else:
            atomic_json(path, manifest)

    def write_shard(self, name: str, payload: Any) -> str:
        if '/' in name or name.startswith('.'):
            raise ValueError('Invalid shard name')
        record = {'schema_version': SCHEMA_VERSION, 'manifest_hash': self.manifest_hash,
                  'payload': payload}
        path = self.root / 'shards' / f'{name}.json'
        if path.exists():
            existing = self.read_shard(name)
            if existing != payload:
                raise ValueError('Completed shard differs; do not overwrite')
            return sha256(path)
        atomic_json(path, record)
        checksum = sha256(path)
        atomic_json(path.with_suffix('.sha256.json'), {'sha256': checksum, 'manifest_hash': self.manifest_hash})
        return checksum

    def read_shard(self, name: str) -> Any:
        path = self.root / 'shards' / f'{name}.json'
        index = json.loads(path.with_suffix('.sha256.json').read_text())
        if index['manifest_hash'] != self.manifest_hash:
            raise ValueError('Shard manifest mismatch')
        record = verified_json(path, index['sha256'])
        if record['manifest_hash'] != self.manifest_hash or record['schema_version'] != SCHEMA_VERSION:
            raise ValueError('Shard contract mismatch')
        return record['payload']

    def completed(self, name: str) -> bool:
        path = self.root / 'shards' / f'{name}.json'
        if not path.exists():
            return False
        self.read_shard(name)
        return True

    def append_attempt(self, record: dict) -> None:
        path = self.root / 'attempts.jsonl'
        row = {'schema_version': SCHEMA_VERSION, 'manifest_hash': self.manifest_hash, **record}
        encoded = canonical_bytes(row) + b'\n'
        with open(path, 'ab') as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())

    def attempts(self) -> list[dict]:
        path = self.root / 'attempts.jsonl'
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if any(row['manifest_hash'] != self.manifest_hash for row in rows):
            raise ValueError('Attempt ledger manifest mismatch')
        return rows
