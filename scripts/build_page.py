"""Builds index.html: embeds both cleaned datasets into src/template.html.
Run from the repo root: python3 scripts/build_page.py"""
import csv, json, os
FILES = ['descriptive.js', 'regcore.js', 'regpanels.js', 'regtune.js', 'clfcore.js', 'clfpanels.js', 'clftune.js']  # concatenated into the page's second script block

def num(v):
    """Return int or float if v parses as a number, else the original string (e.g. '60-79')."""
    try:
        x = float(v)
    except ValueError:
        return v
    return int(x) if x.is_integer() else x

def load(path):
    with open(path, newline='') as f:
        r = csv.reader(f)
        cols = next(r)
        rows = [[num(v) for v in line] for line in r]
    return {'cols': cols, 'rows': rows}

data = {'reg': load('data/hospital_clean.csv'), 'clf': load('data/cdc_clean.csv')}
js = 'const DATA=' + json.dumps(data, separators=(',', ':')) + ';'
html = open('src/template.html', encoding='utf8').read().replace('/*__DATA__*/', js).replace('/*__DESC__*/', '\n'.join(open('src/'+f, encoding='utf8').read() for f in FILES if os.path.exists('src/'+f)))
open('index.html', 'w', encoding='utf8').write(html)
print('index.html written,', len(html) // 1024, 'KB; rows:', {k: len(v['rows']) for k, v in data.items()})
