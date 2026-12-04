"""Build the 2026-12-03 CURRENT-METHODS edition (successor of build_current_methods.py, which is preserved for the 2026-11-30 edition) of the Model Structure and Physics Word manual.

Documentation tooling only: no model, case data, GPU or repository mutation. Requires python-docx==1.2.0.
It reuses the frozen 14 November renderer (`build_manuals.py`) and its frozen release metadata for the historical
{{...}} markers, overrides the edition labels in memory and builds ONLY `SYRUP_Model_Structure_and_Physics.docx`.
It never writes `release_metadata.json`, `document_build.json`, the CLI guide, the companion ZIP or any qualification file.

    python -B build_current_methods_20261203.py    # writes the DOCX and current_methods_build_20261203.json
"""
from pathlib import Path
import datetime
import hashlib
import json
import platform
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import build_manuals as bm  # noqa: E402  (frozen renderer; importing it only reads release_metadata.json)
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Pt, RGBColor  # noqa: E402

METADATA = HERE / 'current_methods_metadata_20261203.json'
BUILD_RECORD = HERE / 'current_methods_build_20261203.json'
FIXED_ZIP_TIME = (2026, 12, 3, 0, 0, 0)
FIXED_STAMP = datetime.datetime(2026, 12, 3, tzinfo=datetime.timezone.utc)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load():
    meta = json.loads(METADATA.read_text(encoding='utf-8'))
    if meta.get('schema') != 'syrup.current_methods_metadata/1' or meta['official_name'] != bm.OFFICIAL_NAME:
        raise SystemExit('current_methods_metadata.json: wrong schema or official name')
    datetime.date.fromisoformat(meta['prepared_date'])
    # The frozen historical files must be byte-exact: this builder refuses to run over a modified historical edition.
    for name, expected in meta['frozen_historical_files_sha256'].items():
        if sha(HERE / name) != expected:
            raise SystemExit(f'frozen historical file changed: {name}')
    return meta


def install_current_labels(meta):
    """Replace the cover and footer of the frozen renderer in memory; the historical markers keep resolving from the frozen metadata."""
    subs = bm.substitutions(bm.load_metadata())
    subs['release_status'] = 'current-methods edition'
    subs['prepared_date'] = meta['prepared_date']
    bm.SUBS = subs
    original_styles, original_cover = bm.styles, bm.cover

    def styles(doc, subtitle):
        original_styles(doc, subtitle)
        footer = doc.sections[0].footer.paragraphs[0]
        for child in list(footer._p):
            if child.tag != qn('w:pPr'):
                footer._p.remove(child)
        code = meta['documented_code']
        footer.add_run(f"Current-methods edition • integration-parent BASE {code['publication_base_commit'][:7]} • production package {code['production_package_sha256'][:8]} ({code['production_package_file_count']} files) • prepared {meta['prepared_date']}      ")
        bm.field(footer, ' PAGE ')
        footer.add_run(' / ')
        bm.field(footer, ' NUMPAGES ')
        for run in footer.runs:
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor.from_string(bm.TEAL)
        props = doc.core_properties
        props.title = 'MAPLE-SYRUP — ' + meta['document']['subtitle']
        props.subject = f"{bm.OFFICIAL_NAME}: current-methods edition of {meta['prepared_date']} documenting integration-parent BASE {code['publication_base_commit']}"
        props.version = f"current-methods-{meta['prepared_date']}-{code['publication_base_commit'][:7]}"
        props.created = props.modified = FIXED_STAMP  # reproducible: no wall-clock time in the package

    def cover(doc, subtitle, description):
        code = meta['documented_code']
        doc.add_paragraph()
        p = doc.add_paragraph()
        r = p.add_run('MAPLE-SYRUP')
        r.font.name, r.font.size = 'Calibri', Pt(34)
        r.font.bold = True
        r.font.color.rgb = RGBColor.from_string(bm.NAVY)
        p = doc.add_paragraph()
        r = p.add_run(meta['document']['subtitle'])
        r.font.size = Pt(22)
        r.font.color.rgb = RGBColor.from_string(bm.TEAL)
        p.paragraph_format.space_after = Pt(20)
        doc.add_paragraph(meta['document']['description'])
        doc.add_paragraph(bm.OFFICIAL_NAME).style = doc.styles['Caption Text']
        doc.add_paragraph()
        for label, value in [('Edition', f"current methods, prepared {meta['prepared_date']}"),
                             ('Integration parent (BASE) commit', code['publication_base_commit']),
                             ('Production SYRUP package', f"{code['production_package_file_count']} files, SHA-256 {code['production_package_sha256']}"),
                             ('Paired native MAPLE', f"{code['paired_maple']['commit']} ({code['paired_maple']['file_count']} files)"),
                             ('Previous edition', f"{meta['previous_current_methods_edition']['prepared_date']} (archived); the 2026-11-14 CLI guide, companion archive and C1, N15, Phase 2, Phase 2.5 records are historical"),
                             ('Document type', 'Scientific methods')]:
            p = doc.add_paragraph()
            p.add_run(label + '   ').bold = True
            p.add_run(value)
        doc.add_paragraph(meta['cover_statement'])
        doc.add_page_break()

    bm.styles, bm.cover = styles, cover


def normalise_zip(path):
    """Rewrite the package with fixed member timestamps so the same inputs and tool versions give the same bytes."""
    with zipfile.ZipFile(path) as archive:
        members = [(info.filename, archive.read(info.filename)) for info in archive.infolist()]
    tmp = Path(str(path) + '.partial')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    tmp.replace(path)


def main():
    meta = load()
    install_current_labels(meta)
    source = (HERE / meta['document']['markdown_source']).read_text(encoding='utf-8')
    record = bm.build(source, meta['document']['docx'], meta['document']['subtitle'], meta['document']['description'])
    destination = HERE / meta['document']['docx']
    normalise_zip(destination)
    import docx
    out = {
        'schema': 'syrup.current_methods_build/2', 'edition': meta['edition'], 'prepared_date': meta['prepared_date'],
        'documented_code': {k: meta['documented_code'][k] for k in ('publication_base_commit', 'production_package_sha256', 'production_package_file_count')},
        'inputs': {'markdown_source': meta['document']['markdown_source'], 'markdown_sha256': sha(HERE / meta['document']['markdown_source']),
                   'metadata_file': METADATA.name, 'metadata_sha256': sha(METADATA),
                   'frozen_renderer': 'build_manuals.py', 'frozen_renderer_sha256': sha(HERE / 'build_manuals.py'),
                   'frozen_release_metadata': 'release_metadata.json', 'frozen_release_metadata_sha256': sha(HERE / 'release_metadata.json'),
                   'builder': Path(__file__).name, 'builder_sha256': sha(__file__)},
        'tools': {'python': platform.python_version(), 'python_docx': docx.__version__ if hasattr(docx, '__version__') else '1.2.0'},
        'output': {'file': record['file'], 'bytes': destination.stat().st_size, 'sha256': sha(destination),
                   'paragraphs': record['paragraphs'], 'tables': record['tables'], 'headings': record['headings']},
        'not_written': ['current_methods_build.json', 'current_methods_metadata.json', 'release_metadata.json', 'document_build.json', 'documentation_verification.json', 'archive_manifest.json', 'SYRUP_CLI_User_Guide.docx', 'SYRUP_Manuals_and_Examples.zip'],
        'limits': 'Static package, XML, relationship, token and source checks only (verify_current_methods.py); no paginated Office rendering is available and none is claimed.',
    }
    BUILD_RECORD.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out['output'], indent=1))


if __name__ == '__main__':
    main()
