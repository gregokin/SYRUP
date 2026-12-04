"""Build the practical Pond parameter-file guide DOCX (documentation tooling only; reuses the frozen 14 November renderer `build_manuals.py`, writes only
SYRUP_Pond_Parameter_File_Guide.docx and pond_guide_build_20261203.json). Requires python-docx 1.2.0 (existing MAPLE .venv).

    python -B build_pond_guide_20261203.py
"""
from pathlib import Path
import datetime
import hashlib
import json
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import build_manuals as bm  # noqa: E402
import build_current_methods_20261203 as bc  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Pt, RGBColor  # noqa: E402

SOURCE = 'pond_parameter_file_guide.md'
DOCX = 'SYRUP_Pond_Parameter_File_Guide.docx'
RECORD = HERE / 'pond_guide_build_20261203.json'
SUBTITLE = 'Pond Parameter-File Guide (maple-syrup-pond)'
DESCRIPTION = 'Practical guide to running the native Pond event from one YAML parameter file: options, defaults, completion, restart, outputs and troubleshooting.'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    meta = bc.load()
    code = meta['documented_code']
    bc.install_current_labels(meta)  # footer/props from the methods edition, then override the cover for this document
    orig_styles = bm.styles

    def styles(doc, subtitle):
        orig_styles(doc, subtitle)
        footer = doc.sections[0].footer.paragraphs[0]
        for child in list(footer._p):
            if child.tag != qn('w:pPr'):
                footer._p.remove(child)
        footer.add_run(f"Pond parameter-file guide • integration-parent BASE {code['publication_base_commit'][:7]} • production package {code['production_package_sha256'][:8]} ({code['production_package_file_count']} files) • prepared {meta['prepared_date']}      ")
        bm.field(footer, ' PAGE ')
        footer.add_run(' / ')
        bm.field(footer, ' NUMPAGES ')
        for run in footer.runs:
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor.from_string(bm.TEAL)
        props = doc.core_properties
        props.title = 'MAPLE-SYRUP — ' + SUBTITLE
        props.subject = f"{bm.OFFICIAL_NAME}: Pond parameter-file guide of {meta['prepared_date']}"
        props.version = f"pond-guide-{meta['prepared_date']}"
        props.created = props.modified = bc.FIXED_STAMP

    def cover(doc, subtitle, description):
        doc.add_paragraph()
        p = doc.add_paragraph()
        r = p.add_run('MAPLE-SYRUP')
        r.font.name, r.font.size, r.font.bold = 'Calibri', Pt(34), True
        r.font.color.rgb = RGBColor.from_string(bm.NAVY)
        p = doc.add_paragraph()
        r = p.add_run(SUBTITLE)
        r.font.size = Pt(22)
        r.font.color.rgb = RGBColor.from_string(bm.TEAL)
        p.paragraph_format.space_after = Pt(20)
        doc.add_paragraph(DESCRIPTION)
        doc.add_paragraph(bm.OFFICIAL_NAME).style = doc.styles['Caption Text']
        doc.add_paragraph()
        for label, value in [('Edition', f"prepared {meta['prepared_date']}"),
                             ('Integration parent (BASE) commit', code['publication_base_commit']),
                             ('Production SYRUP package', f"{code['production_package_file_count']} files, SHA-256 {code['production_package_sha256']}"),
                             ('Paired native MAPLE', f"{code['paired_maple']['commit']} ({code['paired_maple']['file_count']} files)"),
                             ('Companion', 'Model Structure and Physics (current-methods edition), Sections 8.4 and 8.5; docs/pond_hydraulics_options.md'),
                             ('Document type', 'Practical user guide')]:
            p = doc.add_paragraph()
            p.add_run(label + '   ').bold = True
            p.add_run(value)
        doc.add_paragraph('The package digest is the exact code identity; the publication is the Git commit that contains this documentation. The author ran the command on the CPU only. Root independently ran the command tests on the CPU and on one physical GPU, within a bounded scope. See Section 10.')
        doc.add_page_break()

    bm.styles, bm.cover = styles, cover
    record = bm.build((HERE / SOURCE).read_text(encoding='utf-8'), DOCX, SUBTITLE, DESCRIPTION)
    bc.normalise_zip(HERE / DOCX)
    import docx
    out = {'schema': 'syrup.pond_guide_build/1', 'prepared_date': meta['prepared_date'],
           'inputs': {'markdown_source': SOURCE, 'markdown_sha256': sha(HERE / SOURCE), 'metadata_file': bc.METADATA.name, 'metadata_sha256': sha(bc.METADATA),
                      'frozen_renderer_sha256': sha(HERE / 'build_manuals.py'), 'builder': Path(__file__).name, 'builder_sha256': sha(__file__)},
           'tools': {'python': platform.python_version(), 'python_docx': getattr(docx, '__version__', '1.2.0')},
           'output': {'file': DOCX, 'bytes': (HERE / DOCX).stat().st_size, 'sha256': sha(HERE / DOCX), 'paragraphs': record['paragraphs'], 'tables': record['tables'], 'headings': record['headings']},
           'limits': 'Static package/XML/link/placeholder checks only (verify_current_methods_20261203.py); no paginated Office rendering is available and none is claimed.'}
    RECORD.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out['output'], indent=1))


if __name__ == '__main__':
    main()
