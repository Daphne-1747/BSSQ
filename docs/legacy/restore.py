"""Restore the archived experiment under a new directory, validating every member."""
import argparse
import csv
import hashlib
import zipfile
from pathlib import Path


def restore(source, destination):
    destination = destination.resolve()
    count = 0
    for manifest in sorted(source.glob('0[1-4]-*/manifest.csv')):
        with manifest.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for name in sorted({row['archive'] for row in rows}):
            entries = [row for row in rows if row['archive'] == name]
            with zipfile.ZipFile(manifest.parent / name) as archive:
                assert sorted(archive.namelist()) == sorted(row['path'] for row in entries)
                for row in entries:
                    target = (destination / row['path']).resolve()
                    if not target.is_relative_to(destination):
                        raise ValueError(row['path'])
                    data = archive.read(row['path'])
                    digest = hashlib.sha256(data).hexdigest()
                    if digest != row['sha256'] or len(data) != int(row['bytes']):
                        raise ValueError(f'Checksum mismatch in {name}: {target.name}')
                    if target.exists():
                        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                            raise FileExistsError(target)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                    count += 1
    if not count:
        raise ValueError('No stage manifests found.')
    print(f'Verified {count} archived entries in {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    restore(Path(__file__).resolve().parent, args.destination)
