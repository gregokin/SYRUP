"""Native output selection: real completed XML/output pairs, plus refusals on copied files.

This is reporting-only; no executable, input tree, simulation or runtime environment is modified.
"""
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import compare_first_case as C
import extract_native_forcing as E
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

BASE = (FIXTURE_ROOT / "outputs/additional_mahleran_cases")
RFID = BASE / 'RFID_2014'
pytestmark = pytest.mark.skipif(not (RFID / 'fortran_capture/execution.json').exists(),
                                reason='completed campaign RFID reference unavailable')
RFID_DISABLED = {'aspct001.asc', 'dschg001.asc', 'ksat_001.asc', 'pave.asc', 'theta001.asc'}


def test_actual_completed_native_output_profiles():
    for case in ('input_p1', 'input_p2', 'input_p3', 'input_p4', 'RFID_2014'):
        records = []
        for folder in ('fortran_capture', 'fortran_ledger'):
            run = BASE / case / folder
            C.verify_fortran_run(run)
            record = C.selected_stock_files(run)
            expected_disabled = RFID_DISABLED if case == 'RFID_2014' else set()
            assert set(record['disabled']) == expected_disabled
            assert set(record['selected']) == set(C.STOCK_FILES) - expected_disabled
            records.append(record)
        assert records[0] == records[1]


@pytest.fixture
def copied_profile(tmp_path):
    source = RFID / 'fortran_capture'
    target = tmp_path / 'copied'
    target.mkdir()
    shutil.copy2(source / 'mahleran_input.xml', target / 'mahleran_input.xml')
    (target / 'Output').mkdir()
    for name in C.selected_stock_files(source)['selected']:
        shutil.copy2(source / 'Output' / name, target / 'Output' / name)
    return target


def test_missing_enabled_file_is_refused(copied_profile):
    (copied_profile / 'Output/depth001.asc').unlink()
    with pytest.raises(C.CompareError, match='XML-selected numeric output depth001.asc is missing'):
        C.selected_stock_files(copied_profile)


def test_disabled_file_is_not_silently_ignored(copied_profile):
    (copied_profile / 'Output/aspct001.asc').write_text('unexpected stale output')
    with pytest.raises(C.CompareError, match='XML-disabled numeric output aspct001.asc unexpectedly exists'):
        C.selected_stock_files(copied_profile)


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'invalid_boolean'])
def test_selector_must_be_explicit_unique_and_boolean(copied_profile, change):
    path = copied_profile / 'mahleran_input.xml'
    tree = ET.parse(path)
    group = tree.getroot().find('mahleran_output_files')
    node = group.find('aspectfileimg')
    if change == 'missing':
        group.remove(node)
    elif change == 'duplicate':
        ET.SubElement(group, 'aspectfileimg').text = 'false'
    else:
        node.text = 'yes'
    tree.write(path)
    with pytest.raises(C.CompareError, match='aspectfileimg must occur once and be true or false'):
        C.selected_stock_files(copied_profile)


def test_real_rfid_capture_extracts_selected_outputs_and_exact_rates(tmp_path):
    out = tmp_path / 'forcing'
    result = E.extract(RFID / 'fortran_ledger', RFID / 'fortran_capture', out, 'RFID_2014')
    assert len(result['stock_numeric_outputs_identical']) == 9
    assert all(result['stock_numeric_outputs_identical'].values())
    assert set(result['stock_output_selection']['capture']['disabled']) == RFID_DISABLED
    assert 'base (unscaled)' in result['depth_label']
    steps = C.CD.load_steps(RFID / 'fortran_capture/Output' / C.CD.STEPS_NAME)
    csv = np.loadtxt(out / 'applied_rainfall.csv', delimiter=',', skiprows=1)
    assert np.array_equal(csv[:, 2], steps['rval_applied_mm_s'] * 3600.0)
    assert result['steps'] == 2700
