import os
import base64, json
from pathlib import Path
H = Path(__file__).parent
OUT = Path(os.environ.get('COFFEE_ANNOT_DIR') or H / 'pages'); OUT.mkdir(exist_ok=True)
W = json.loads((H / 'windows/windows.json').read_text())
png = lambda wid: 'data:image/png;base64,' + base64.b64encode((H / f'windows/png/{wid}.png').read_bytes()).decode()
r1 = [dict(id=w['id'], group='main', png=png(w['id'])) for w in W['main']] + [dict(id=w['id'], group='reserve', png=png(w['id'])) for w in W['reserve']]
r2 = [dict(id=f'R{n}', group='main', png=png(src)) for n, src in enumerate(W['repeat'], 1)]
tpl = (H / 'template.html').read_text()
for name, data, rnd, title, dfile in (('第一轮.html', r1, 1, '晶体手描（第一轮）', 'data1.js'), ('第二轮_重复.html', r2, 2, '晶体手描（第二轮，重复窗口）', 'data2.js')):
    (OUT / dfile).write_text('window.DATA=' + json.dumps(dict(windows=data)) + ';\n')
    (OUT / name).write_text(tpl.replace('__TITLE__', title).replace('__ROUND__', str(rnd)).replace('__DATA__', dfile))
# the mapping from window to droplet stays out of the pages (the annotator does not see sample or concentration)
(OUT / '窗口来源_标注完成前不要看.json').write_text(json.dumps(W, ensure_ascii=False, indent=1))
print(sorted(p.name for p in OUT.iterdir()), sum(p.stat().st_size for p in OUT.iterdir()) // 1000, 'kB')
