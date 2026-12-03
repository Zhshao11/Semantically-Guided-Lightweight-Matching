#!/usr/bin/env python3
"""Read the author's original public ZIP directory by byte ranges and audit splits.

Downloads the ZIP tail and central directory only. It does not read/decode test
images, run a model, extract the full archive, or modify any frozen manifests.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SIZE = 1866524821
ARCHIVE_URL = ('https://drive.usercontent.google.com/download?'
               'id=10gySGfj0-pH1N2TeZWYU1H38OskzKC27&export=download&confirm=t')


def fetch_range(start, end, tag):
    request = urllib.request.Request(
        ARCHIVE_URL + '&protocol_audit=' + tag,
        headers={'User-Agent': 'OSDatasetProtocolAudit/1.0', 'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(request, timeout=45) as response:
        expected = f'bytes {start}-{end}/{ARCHIVE_SIZE}'
        if response.status != 206 or response.headers.get('Content-Range') != expected:
            raise ValueError('Server did not honor byte-range contract; full download refused')
        payload = response.read(end - start + 2)
    if len(payload) != end - start + 1:
        raise ValueError('Unexpected byte-range payload length')
    return payload


def parse_directory(payload):
    records, offset = [], 0
    while offset < len(payload):
        fields = struct.unpack('<4s6H3L5H2L', payload[offset:offset+46])
        if fields[0] != b'PK\x01\x02':
            raise ValueError(f'Bad central-directory record at {offset}')
        flags, crc, size = fields[3], fields[7], fields[9]
        name_length, extra_length, comment_length = fields[10:13]
        name = payload[offset+46:offset+46+name_length].decode('utf-8' if flags & 0x800 else 'cp437')
        if flags & 1:
            raise ValueError('Encrypted archive is unsupported')
        records.append(dict(path=name, size=size, crc32=f'{crc:08x}'))
        offset += 46 + name_length + extra_length + comment_length
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-inventory', default='reports/data_geometry_v1/file_inventory.jsonl')
    parser.add_argument('--output', default='reports/os_split_reaudit_v1/official_archive_live_recheck.json')
    args = parser.parse_args()
    tail = fetch_range(ARCHIVE_SIZE-131072, ARCHIVE_SIZE-1, 'tail')
    position = tail.rfind(b'PK\x05\x06')
    if position < 0:
        raise ValueError('No ZIP end record')
    _, disk, directory_disk, entries_disk, entries, size, start, comment = struct.unpack('<4s4H2LH', tail[position:position+22])
    if disk or directory_disk or entries_disk != entries or size > 8*1024*1024:
        raise ValueError('Unsupported multidisk or unexpectedly large directory')
    central = fetch_range(start, start+size-1, 'central')
    records = parse_directory(central)
    if len(records) != entries:
        raise ValueError('Directory entry count mismatch')
    local = {r['path']: r for r in map(json.loads, (ROOT/args.local_inventory).read_text().splitlines())}
    compared, missing, mismatches, expected_local_paths = 0, [], [], set()
    counts = defaultdict(Counter)
    ids = defaultdict(lambda: defaultdict(set))
    for record in records:
        name = record['path']
        if name.endswith('/'):
            continue
        local_name = 'Patch-level Subset/' + name
        expected_local_paths.add(local_name)
        other = local.get(local_name)
        if other is None:
            missing.append(local_name)
        else:
            compared += 1
            if (record['size'], record['crc32']) != (other['size_bytes'], other['crc32']):
                mismatches.append(local_name)
        if name.endswith('.png'):
            _, resolution, split, filename = name.split('/')
            modality = 'optical' if filename.startswith('opt') else 'sar'
            counts[(int(resolution), split)][modality] += 1
            ids[(int(resolution), split)][modality].add(filename[3:-4])
    for key, modalities in ids.items():
        if modalities['optical'] != modalities['sar']:
            raise ValueError(f'Unpaired official files: {key}')
    extra = sorted(name for name in local if name.startswith('Patch-level Subset/OSdataset/') and name not in expected_local_paths)
    expected_counts = {(256, 'train'):8044, (256, 'val'):952, (256, 'test'):1696,
                       (512, 'train'):2011, (512, 'val'):238, (512, 'test'):424}
    for key, number in expected_counts.items():
        if dict(counts[key]) != dict(optical=number, sar=number):
            raise ValueError(f'Official split differs: {key}; do not silently change frozen data')
    report = dict(source='https://github.com/xym2009/OSdataset',
                  archive='https://drive.google.com/file/d/10gySGfj0-pH1N2TeZWYU1H38OskzKC27/view',
                  archive_size_bytes=ARCHIVE_SIZE, central_directory_sha256=hashlib.sha256(central).hexdigest(),
                  directory_entries=len(records), file_entries=sum(not r['path'].endswith('/') for r in records),
                  local_compared=compared, missing=missing, extra=extra, size_crc_mismatches=mismatches,
                  splits=[dict(resolution=res, split=split, **dict(counter), pairs=counter['optical'])
                          for (res, split), counter in sorted(counts.items())],
                  full_archive_downloaded=False, full_archive_sha256_verified=False,
                  test_image_contents_read=False, network_inference=False,
                  official_scene_disjoint_split_verified=False,
                  passed=not (missing or extra or mismatches))
    output = ROOT/args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
