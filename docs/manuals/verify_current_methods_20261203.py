"""Narrow static verifier for the 2026-12-03 CURRENT-METHODS edition (and the Pond guide DOCX) (standard library only; reads files, runs no model).

Checks: build record hashes, frozen historical files byte-exact, production source package digest, DOCX ZIP/CRC/XML/relationships,
bookmarks and internal links, headings against the Markdown source, required current-method text, absence of placeholders and
absolute paths, and that relative Markdown links of the touched documentation pages resolve. It does NOT replace or weaken the
frozen historical `verify_archive_v4.py`, and it claims no paginated Office rendering.

    python3 -B verify_current_methods_20261203.py
"""
from pathlib import Path
import hashlib
import json
import posixpath
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
PKG = '{http://schemas.openxmlformats.org/package/2006/relationships}'
failures, passed = [], []


def check(name, ok, detail=''):
    (passed if ok else failures).append(f'{name}{": " + detail if detail and not ok else ""}')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    meta = json.loads((HERE / 'current_methods_metadata_20261203.json').read_text(encoding='utf-8'))
    rec = json.loads((HERE / 'current_methods_build_20261203.json').read_text(encoding='utf-8'))
    docx = HERE / meta['document']['docx']

    # 1. build record and inputs
    check('docx sha256 equals build record', sha(docx) == rec['output']['sha256'])
    check('docx byte count equals build record', docx.stat().st_size == rec['output']['bytes'])
    for key, name in (('markdown_sha256', 'markdown_source'), ('metadata_sha256', 'metadata_file'), ('frozen_renderer_sha256', 'frozen_renderer'),
                      ('frozen_release_metadata_sha256', 'frozen_release_metadata'), ('builder_sha256', 'builder')):
        check(f'input {name} matches build record', sha(HERE / rec['inputs'][name]) == rec['inputs'][key])
    check('record carries no absolute path', '/home/' not in json.dumps(rec) and '/tmp/' not in json.dumps(rec))

    # 2. frozen historical files byte-exact
    for name, expected in meta['frozen_historical_files_sha256'].items():
        check(f'frozen historical file unchanged: {name}', sha(HERE / name) == expected)

    # 3. production source package digest (documented code)
    code = meta['documented_code']
    manifest = json.loads((HERE / code['source_manifest']).read_text())
    root = (HERE / code['package_root']).resolve()
    actual = {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    digest = hashlib.sha256(''.join(f'{k}\0{actual[k]}\n' for k in sorted(actual)).encode()).hexdigest()
    check('source files equal manifest', actual == manifest['files'])
    check('source package digest equals documented package', digest == code['production_package_sha256'] == manifest['digest_sha256'] and len(actual) == code['production_package_file_count'])

    # 4. DOCX package
    with zipfile.ZipFile(docx) as z:
        check('zip CRC', z.testzip() is None)
        names = z.namelist()
        check('unique members', len(names) == len(set(names)))
        trees = {}
        for n in names:
            if n.endswith(('.xml', '.rels')):
                try:
                    trees[n] = ET.fromstring(z.read(n))
                except ET.ParseError as exc:
                    check(f'xml parses {n}', False, str(exc))
        check('all xml parts parse', all(n in trees for n in names if n.endswith(('.xml', '.rels'))))
        for n, tree in trees.items():  # relationship targets exist
            if n.endswith('.rels'):
                base = posixpath.dirname(posixpath.dirname(n))
                for rel in tree.findall(PKG + 'Relationship'):
                    if rel.get('TargetMode') == 'External':
                        continue
                    target = rel.get('Target')
                    path = posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join(base, target))
                    check(f'relationship target exists {n}:{target}', path in names)
        doc = trees['word/document.xml']
        text = '\n'.join(''.join(t.text or '' for t in p.iter(W + 't')) for p in doc.iter(W + 'p'))
        bookmarks = {b.get(W + 'name') for b in doc.iter(W + 'bookmarkStart')}
        anchors = {h.get(W + 'anchor') for h in doc.iter(W + 'hyperlink') if h.get(W + 'anchor')}
        check('internal links resolve to bookmarks', anchors <= bookmarks and bool(anchors))
        footer = ''.join(''.join(t.text or '' for t in trees[n].iter(W + 't')) for n in trees if n.startswith('word/footer'))
        check('footer names the current edition and package', 'Current-methods edition' in footer and code['production_package_sha256'][:8] in footer and code['publication_base_commit'][:7] in footer)
        core = z.read('docProps/core.xml').decode()
        check('core properties fixed to the edition date', '2026-12-03' in core)
        check('media files present', any(n.startswith('word/media/') for n in names))

    # 5. headings against the Markdown source
    md = (HERE / meta['document']['markdown_source']).read_text(encoding='utf-8')
    tops = [l[3:].replace('`', '') for l in md.splitlines() if l.startswith('## ')]
    paras = [(p.find(f'{W}pPr/{W}pStyle').get(W + 'val') if p.find(f'{W}pPr/{W}pStyle') is not None else '', ''.join(t.text or '' for t in p.iter(W + 't'))) for p in doc.iter(W + 'p')]
    h1 = [t for s, t in paras if s == 'Heading1']
    check('Heading 1 list is Contents + every ## title in order', h1 == ['Contents'] + tops, f'{h1[:3]} ...')
    for title in ('Current methods and status (2026-12-03)', '8. Pond filling', '16. Phase 3', '17. Completion limits', '18. Open items'):
        check(f'heading present: {title}', any(t.startswith(title) for t in tops))
    check('current-methods section precedes the Abstract', tops.index(next(t for t in tops if t.startswith('Current methods'))) < tops.index('Abstract'))
    check('every Heading 2/3 of the Markdown is present', all(any(l[l.index(' ') + 1:].replace('`', '').replace('**', '') in t for _, t in paras) for l in md.splitlines() if re.match(r'^#{3,4} ', l)))

    # 6. content
    for token in meta['required_text']:
        check(f'required text present: {token}', token in text)
    check('no unresolved {{marker}}', '{{' not in text and '}}' not in text)
    check('no pending/draft placeholder', '@RELEASE_' not in text and 'not recorded (metadata' not in text and 'TODO' not in text)
    check('no absolute local path in the document', '/home/okin' not in text and '/tmp/' not in text)
    check('historical edition label retained for C1 release', 'historical CLI release' in text)
    check('historical identities still resolve (C1 e40a1b8)', 'e40a1b8fc56a96920db4ffbd182d4068fa5de3e8' in text)
    check('current edition does not call C1/N15/P2/P2.5 a current qualification', 'historical reproduction source' in text)
    check('no stale present-tense claim that field capacity is 6 kPa by default', 'field capacity at −6 kPa' not in text and 'Phase 3 (observations) are later' not in text)

    # 7. relative links of the touched documentation pages
    pages = ['docs/current_status.md', 'docs/manuals/README.md', 'README.md', 'docs/subsurface_hydrology/development_phases_20261109.md', 'docs/subsurface_hydrology/design.md',
             'docs/subsurface_hydrology/implementation.md', 'docs/subsurface_hydrology/phase3_validation_plan.md', 'docs/conservative_water/flat_pond_followup.md', 'docs/conservative_water/current_status.md', 'docs/pond_hydraulics_options.md', 'docs/pond_publication_qualification.md', 'docs/pond_donor_limiter/README.md',
             'docs/pond_method5/README.md', 'docs/pond_implicit_pressure/README.md', 'docs/pond_momentum_damping/README.md', 'docs/pond_windowed/README.md', 'docs/splash_and_overflow/README.md']
    for page in pages:
        p = REPO / page
        body = re.sub(r'`[^`]*`', '', p.read_text(encoding='utf-8'))
        bad = [t for t in re.findall(r'\]\(([^)\s]+)\)', body) if not t.startswith(('http', '#', 'mailto:')) and not (p.parent / t.split('#')[0]).exists()]
        check(f'links resolve in {page}', not bad, str(bad[:4]))
    check('current_status linked from main README and manuals README', 'docs/current_status.md' in (REPO / 'README.md').read_text() and 'current_status.md' in (HERE / 'README.md').read_text())


    # 8. the Pond parameter-file guide DOCX
    grec = json.loads((HERE / 'pond_guide_build_20261203.json').read_text(encoding='utf-8'))
    gdocx = HERE / grec['output']['file']
    check('guide docx sha256 equals its build record', sha(gdocx) == grec['output']['sha256'] and gdocx.stat().st_size == grec['output']['bytes'])
    for key, name in (('markdown_sha256', 'markdown_source'), ('metadata_sha256', 'metadata_file'), ('frozen_renderer_sha256', None), ('builder_sha256', 'builder')):
        if name:
            check(f'guide input {name} matches its record', sha(HERE / grec['inputs'][name]) == grec['inputs'][key])
    check('guide record carries no absolute path', '/home/' not in json.dumps(grec) and '/tmp/' not in json.dumps(grec))
    with zipfile.ZipFile(gdocx) as z:
        check('guide zip CRC', z.testzip() is None)
        gnames = z.namelist()
        gtrees = {}
        for n in gnames:
            if n.endswith(('.xml', '.rels')):
                try:
                    gtrees[n] = ET.fromstring(z.read(n))
                except ET.ParseError as exc:
                    check(f'guide xml parses {n}', False, str(exc))
        check('guide: all xml parts parse', all(n in gtrees for n in gnames if n.endswith(('.xml', '.rels'))))
        for n, tree in gtrees.items():
            if n.endswith('.rels'):
                base = posixpath.dirname(posixpath.dirname(n))
                for rel in tree.findall(PKG + 'Relationship'):
                    if rel.get('TargetMode') == 'External':
                        continue
                    target = rel.get('Target')
                    path = posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join(base, target))
                    check(f'guide relationship target exists {n}:{target}', path in gnames)
        gdoc = gtrees['word/document.xml']
        gtext = '\n'.join(''.join(t.text or '' for t in p.iter(W + 't')) for p in gdoc.iter(W + 'p'))
        gmd = (HERE / grec['inputs']['markdown_source']).read_text(encoding='utf-8')
        gparas = [(p.find(f'{W}pPr/{W}pStyle').get(W + 'val') if p.find(f'{W}pPr/{W}pStyle') is not None else '', ''.join(t.text or '' for t in p.iter(W + 't'))) for p in gdoc.iter(W + 'p')]
        gh1 = [t for s, t in gparas if s == 'Heading1']
        gtops = [l[3:].replace('`', '') for l in gmd.splitlines() if l.startswith('## ')]
        check('guide Heading 1 list is Contents + every ## title in order', gh1 == ['Contents'] + gtops, f'{gh1[:3]}')
        for token in ('maple-syrup-pond', 'limiter: "off"', 'horizon_only', 'finalize', 'retain_water', code['publication_base_commit'], code['production_package_sha256'], 'CPU only', 'Independent Root verification', 'pond_comparison_results.md'):
            check(f'guide required text present: {token}', token in gtext)
        check('guide: no unresolved marker or placeholder', '{{' not in gtext and 'TODO' not in gtext and '@RELEASE_' not in gtext)
        check('guide: no absolute local path', '/home/okin' not in gtext and '/tmp/' not in gtext)
        gcore = z.read('docProps/core.xml').decode()
        check('guide core properties fixed to the edition date', '2026-12-03' in gcore)
    # 9. archived previous edition and the README link to both documents
    archived = HERE / meta['previous_current_methods_edition']['docx_archived_as']
    old_rec = json.loads((HERE / 'current_methods_build.json').read_text(encoding='utf-8'))
    check('archived 2026-11-30 DOCX equals its own build record', archived.is_file() and sha(archived) == old_rec['output']['sha256'])
    readme = (HERE / 'README.md').read_text(encoding='utf-8')
    check('manuals README links the guide, the new edition and the archived edition', 'SYRUP_Pond_Parameter_File_Guide.docx' in readme and 'current_methods_metadata_20261203.json' in readme and archived.name in readme)

    print(json.dumps({'passed': len(passed), 'failed': len(failures), 'failures': failures}, indent=1))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
