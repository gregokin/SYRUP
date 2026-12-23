"""New, explicit legacy accepted-boundary migration evidence (CUDA cold path).

This is an external acceptance attestation authenticated by the coordinator's
expected SHA256, then bound to every physical field before native publication.
It does not manufacture a historical completion token or reconstruct lost
accounting. Ordinary saved-state soil seeds alone never authorize a Boundary.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat

import numpy as np

SCHEMA = 'maple_syrup.legacy_accepted_boundary_evidence.cuda.v1'
MAX_BYTES = 4 << 20
SHA = re.compile(r'[0-9a-f]{64}\Z')


def _fail(message):
    from maple_syrup.floating_wind_handoff_cuda import WindHandoffError
    raise WindHandoffError(message)


def _read(path, expected):
    if type(expected) is not str or SHA.fullmatch(expected) is None:
        _fail('a trusted legacy accepted-evidence SHA256 is required')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(Path(path), flags)
    with os.fdopen(fd, 'rb') as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_BYTES:
            _fail('legacy accepted evidence must be a bounded regular file')
        raw = handle.read(MAX_BYTES + 1)
        after = os.fstat(handle.fileno())
    stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if stamp(before) != stamp(after) or len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != expected:
        _fail('legacy accepted evidence changed or differs from its trusted digest')

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                _fail('duplicate legacy accepted-evidence key')
            result[key] = value
        return result

    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda x: _fail('nonfinite legacy evidence'))
    except (ValueError, UnicodeDecodeError) as exc:
        _fail('malformed legacy accepted evidence: ' + str(exc))


def _fields(value, path):
    if hasattr(value, 'dtype') and hasattr(value, 'shape'):
        yield path, value
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _fields(getattr(value, field.name), path + '.' + field.name)
    else:
        yield path, value


def verify_accepted_evidence_cuda(path, expected_sha256, *, cp, owner, bed, routing, qx_m2_s, qy_m2_s):
    """Authenticate the new migration attestation and exact current payload.

    The caller must already have admitted HASH_CHUNK_BYTES and MAX_BYTES host
    scratch. No arrays are adopted, modified or advanced; device hashes stream
    through MAPLE's counted transfers. All returned metadata is plain scalars.
    """
    from maple_syrup import floating_soil_layers_cuda as fcu

    record = _read(path, expected_sha256)
    keys = {'schema', 'accepted_time_hex', 'config_sha256', 'arrays', 'bed_scalars', 'routing', 'source_evidence'}
    if type(record) is not dict or set(record) != keys or record['schema'] != SCHEMA:
        _fail('invalid legacy accepted-evidence schema')
    if record['accepted_time_hex'] != float(owner.state.t_s).hex() or record['config_sha256'] != owner.config.sha256:
        _fail('legacy acceptance attestation names another clock or soil law')
    refs = record['source_evidence']
    required = {'snapshot', 'setup', 'failure', 'closures', 'fixed_outlets', 'original_source_lock', 'input_manifest', 'genesis_manifest'}
    if type(refs) is not dict or set(refs) != required or any(type(v) is not str or SHA.fullmatch(v) is None for v in refs.values()):
        _fail('legacy acceptance must identify every externally authenticated source')
    top, held, datum = routing
    route = dict(topology_sha256=top.topology_sha256, source_sha256=top.source_sha256,
                 identity_sha256=top.identity_sha256, generation=int(top.generation))
    if record['routing'] != route:
        _fail('legacy acceptance attestation names another carried routing reference')
    arrays, scalars = {}, {}
    for name, value in _fields(bed, 'bed'):
        if hasattr(value, 'dtype') and hasattr(value, 'shape'):
            arrays[name] = value
        elif type(value) is float:
            scalars[name] = {'float_hex': value.hex()}
        elif type(value) is int:
            scalars[name] = value
        else:
            _fail('unsupported scalar in legacy native bed: ' + name)
    arrays.update(soil_water_m=owner.state.water_m, wetting_m=owner.matrix_history.wetting_m,
                  cumulative_intake_m=owner.matrix_history.cumulative_intake_m, surface_depth_m=bed.water.depth_m,
                  qx_m2_s=qx_m2_s, qy_m2_s=qy_m2_s, routing_source_m=held,
                  datum_initial_full_m=datum.initial_full_m, datum_initial_committed_m=datum.initial_committed_m)
    if record['bed_scalars'] != scalars or type(record['arrays']) is not dict or set(record['arrays']) != set(arrays):
        _fail('legacy acceptance attestation physical-field census or scalar metadata differs')
    for name, value in arrays.items():
        entry = record['arrays'][name]
        if type(entry) is not dict or set(entry) != {'dtype', 'shape', 'sha256'} or entry['dtype'] != value.dtype.str or entry['shape'] != list(value.shape):
            _fail('legacy acceptance array shape or dtype differs: ' + name)
        if type(value) is cp.ndarray:
            digest = fcu.stream_hash(cp, [(name, value)], b'legacy-accepted-boundary-v1')
        elif type(value) is np.ndarray and value.flags.c_contiguous:
            h = hashlib.sha256(b'legacy-accepted-boundary-v1')
            h.update(f'{name}|{value.dtype}|{tuple(value.shape)}\0'.encode())
            h.update(memoryview(value).cast('B'))
            digest = h.hexdigest()
        else:
            _fail('legacy acceptance physical field has a foreign backend: ' + name)
        if digest != entry['sha256']:
            _fail('legacy acceptance array bytes differ: ' + name)
    return dict(schema=SCHEMA, sha256=expected_sha256, external_acceptance_attestation=True,
                physical_fields_verified=len(arrays), historical_completion_token=False, source_evidence=dict(refs))
