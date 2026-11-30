"""input_p1 modern-XML companion preparation: identity guards, declared transformations, compatibility with the
existing run_mahleran.py source checks and the strict Plot1 importer audit. Reads the real root inputs/builds
read-only and writes only under pytest tmp_path. No MAHLERAN or SYRUP storm is executed."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import prepare_p1 as P
import pytest
from prepare_mahleran import inventory

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (P.DEFAULT_MANIFEST.is_file() and (P.DEFAULT_REFERENCE / "mahleran_input.xml").is_file()
         and (P.BUILDS[P.DEFAULT_LEDGER_BUILD]["build"] / "build.json").is_file()),
    reason="root SYRUP inputs, MAHLERAN reference or corrected ledger build not present")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    out = tmp_path_factory.mktemp("p1") / "prepared"
    report = P.prepare(out)  # current default: the corrected ledger build
    return out, report


def _root_xml():
    return (P.DEFAULT_REFERENCE / "mahleran_input.xml").read_bytes()


def test_effective_xml_has_only_declared_edits():
    xml, edits = P.effective_xml(_root_xml())
    tree = ET.fromstring(xml)
    assert [tree.find("particle_size_map").find(f"phi_{k}").text for k in range(1, 7)] == \
        [f"plot1_phi{k}.asc" for k in range(1, 7)]
    assert tree.find("vegetation-cover_map").get("value") == P.VEG_ZERO
    assert tree.find("pavement_map").get("value") == "p1pavcoverveg.asc"
    assert tree.find("finalInfiltrationRateDistribution").get("value") == "deterministic"
    assert tree.find("update_topography").get("value") == "n"
    assert len(edits) == 9
    with pytest.raises(P.PrepareError, match="audited pin"):
        P.effective_xml(_root_xml() + b" ")


def test_path_and_ksat_edits_alone_reproduce_executed_phase7_xml():
    """Edits 1-2 are exactly the earlier executed deterministic-ksat XML; only grains/vegetation are new.
    HISTORICAL READ-ONLY fixture: the Phase 7b ledger_v3 source XML is read for its input identity only; that build is
    not admitted for preparation (see test_current_build_policy)."""
    executed = P.BUILDS["ledger_v3"]["build"].parent / "mahleran_ledger_source_v3/mahleran_input.xml"
    if not executed.is_file():
        pytest.skip("Phase 7b ledger source not present")
    text = _root_xml().decode()
    for _, old, new in P.XML_EDITS[:3]:
        text = text.replace(old, new)
    assert text.encode() == executed.read_bytes()


def test_zero_vegetation_keeps_header_and_shape():
    src = P.lf_normalize("v", (P.DEFAULT_UPSTREAM / "input_p1" / P.VEG_SOURCE).read_bytes())
    hdr0, nr, nc, rows0 = P.read_ascii_grid("v", src)
    assert any(v > 0 for r in rows0 for v in r)
    hdr, nr2, nc2, rows = P.read_ascii_grid("z", P.zero_vegetation(src))
    assert (hdr, nr2, nc2) == (hdr0, nr, nc) and all(v == 0.0 for r in rows for v in r)


def test_lf_normalization_refuses_bare_cr_and_grid_checks_shape():
    assert P.lf_normalize("x", b"a\r\nb\r\n") == b"a\nb\n"
    with pytest.raises(P.PrepareError, match="bare CR"):
        P.lf_normalize("x", b"a\rb\n")
    bad = b"ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\nnodata_value -9999\n1 2\n3\n"
    with pytest.raises(P.PrepareError, match="row with 1 values"):
        P.read_ascii_grid("bad", bad)


def test_upstream_identity_is_enforced(tmp_path):
    copy = tmp_path / "source"
    shutil.copytree(P.DEFAULT_UPSTREAM / "input_p1", copy / "input_p1")
    P.verify_upstream(copy, P.DEFAULT_MANIFEST)
    (copy / "input_p1/p1dem.asc").write_bytes((copy / "input_p1/p1dem.asc").read_bytes() + b"0")
    with pytest.raises(P.PrepareError, match="p1dem.asc changed"):
        P.verify_upstream(copy, P.DEFAULT_MANIFEST)
    (copy / "input_p1/extra.asc").write_bytes(b"")
    with pytest.raises(P.PrepareError, match="extra"):
        P.verify_upstream(copy, P.DEFAULT_MANIFEST)
    fake = tmp_path / "manifest.json"
    fake.write_bytes(P.DEFAULT_MANIFEST.read_bytes() + b"\n")
    with pytest.raises(P.PrepareError, match="manifest"):
        P.verify_upstream(P.DEFAULT_UPSTREAM, fake)


def test_dat_audit_reports_without_migrating():
    dat = P.lf_normalize("d", (P.DEFAULT_UPSTREAM / "input_p1/mahleran_input.dat").read_bytes())
    audit = P.audit_dat(dat, _root_xml())
    assert "NOT verified" in audit["status"]
    assert audit["anchored_maps"]["dat_phi_maps"] == [f"plot1_phi{k}" for k in range(1, 7)]
    g = audit["anchored_grain_coefficients"]
    assert g["c"]["equal"] and g["max"]["equal"] and not g["a"]["equal"]
    assert g["b"]["dat"][0] == 1.24 and g["b"]["xml"][0] == 1.2
    assert max(g["d"]["dat_over_xml"]) - min(g["d"]["dat_over_xml"]) < 1e-3  # constant 1.4723 scale


def test_prepared_tree_satisfies_run_mahleran_checks(prepared):
    out, report = prepared
    manifest = json.loads((out / "benchmark_manifest.json").read_text())
    assert inventory(out) == manifest["prepared_sha256"]
    assert inventory(Path(manifest["reference_root"])) == manifest["original_sha256"]
    assert manifest["build"]["name"] == P.DEFAULT_LEDGER_BUILD == "ledger_local_rain"
    info = json.loads((P.BUILDS[P.DEFAULT_LEDGER_BUILD]["build"] / "build.json").read_text())
    assert all(P.sha(out / n) == h for n, h in info["source_sha256"].items()) and len(info["source_sha256"]) == 95
    assert P.sha(out / P.CORRECTED_INFILT_PATH) == P.CORRECTED_INFILT_SHA256 == manifest["build"]["infilt_for_sha256"]
    staged = sorted(p.name for p in (out / "Input/input_p1").iterdir())
    assert staged == sorted(set(P.referenced_files((out / "mahleran_input.xml").read_bytes()).values()))
    assert not any(b"\r" in (out / "Input/input_p1" / n).read_bytes() for n in staged if n != "p1dem.asc")
    assert P.VEG_SOURCE not in staged and (out / "Output").is_dir() and not any((out / "Output").iterdir())
    assert "NOT a v1.01.4 DAT reproduction" in report["case"]


def test_prepare_refuses_existing_or_overlapping_output(prepared, tmp_path):
    out, _ = prepared
    with pytest.raises(P.PrepareError, match="exists"):
        P.prepare(out)
    with pytest.raises(P.PrepareError, match="overlaps"):
        P.prepare(P.DEFAULT_REFERENCE / "new_dir_never_created")
    with pytest.raises(P.PrepareError, match="unknown build"):
        P.prepare(tmp_path / "x", "nope")
    with pytest.raises(P.PrepareError, match="HISTORICAL build compiled from the uncorrected infilt.for"):
        P.prepare(tmp_path / "y", "ledger_v3")  # the former default is refused before anything is written
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


def test_strict_plot1_importer_audit_accepts_companion(prepared, tmp_path):
    """The existing strict recipe, unchanged, audits the companion via --mahleran-root (no MAPLE compile)."""
    from maple_syrup.case_import import audit_plot1, load_recipe
    out, _ = prepared
    recipe = load_recipe(ROOT / "cases/plot1/recipe.yaml", mahleran_root=out)
    case = tmp_path / "case"
    case.mkdir()
    audit = audit_plot1(recipe, case)
    gm = audit.report["grain_maps"]
    assert gm["xml_references"] == [f"plot1_phi{k}.asc" for k in range(1, 7)]
    assert gm["correction_applied"] is False
    assert float(abs(audit.fields["vegetation_cover_fraction"]).max()) == 0.0
    assert float(audit.fields["pavement_cover_fraction"].max()) > 0.0
