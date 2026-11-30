"""Turn the blank D7 page into the review page with the AI outlines preloaded. usage: build_review.py D7_DIR ANN_DIR"""
import json
import re
import sys
from pathlib import Path

D, A = Path(sys.argv[1]), Path(sys.argv[2])
data = json.loads((D / 'data.js').read_text().split('=', 1)[1].rstrip().rstrip(';'))
missing = []
for it in data['items']:
    f = A / f"{it['id']}.json"
    if not f.exists():
        missing.append(it['id'])
        continue
    it['ai'] = [[round(x, 1), round(y, 1)] for x, y in json.loads(f.read_text())['poly']]
assert not missing, f'no outline for {missing}'
(D / 'data_review.js').write_text('window.DATA=' + json.dumps(data) + ';\n')
t = (D / '液滴手描.html').read_text()


def sub(old, new, count=1):
    global t
    assert t.count(old) == count, (old[:60], t.count(old))
    t = t.replace(old, new)


sub('液滴手描（D7）', '液滴审核（AI 预描，请检查）', 2)
sub('<script src="data.js"></script>', '<script src="data_review.js"></script>')
old_key = re.search(r"KEY = '[\w-]*droplet-d7', MIN = 20;", t)
assert old_key, 'storage key of the blank page not found'
sub(old_key.group(0), "KEY = 'droplet-review';")
sub("D.forEach(d => state[d.id] = {poly:null, seconds:0, edits:0});",
    "D.forEach(d => state[d.id] = {poly:d.ai.map(q => q.slice()), seen:false, seconds:0, edits:0});\n"
    "const changed = d => JSON.stringify(state[d.id].poly) !== JSON.stringify(d.ai);")
sub("return {tool:'droplet-d7', version:1, exported:new Date().toISOString(), image_size:[W,H], items:state};",
    "return {tool:'droplet-d7', mode:'ai-review', version:1, exported:new Date().toISOString(), image_size:[W,H], changed:D.filter(changed).map(d => d.id), items:state};")
a = t.index("  let run = 0;")
b = t.index("  const c = nav.querySelector")
t = t[:a] + """  const seen = D.filter(d => state[d.id].seen).length, mod = D.filter(changed).length;
  $('progress').textContent = `已看 ${seen} / ${D.length}，您改动了 ${mod} 滴`;
  if(seen === D.length) $('msg').textContent = '全部看完。请点“导出结果”。';
  const nav = $('list'); nav.textContent = '';
  D.forEach((d,i) => {
    const b = document.createElement('button'); b.setAttribute('aria-current', i===cur); b.textContent = (changed(d) ? '✎ ' : state[d.id].seen ? '✓ ' : '') + d.id; b.onclick = () => go(i); nav.appendChild(b);
  });
""" + t[b:]
sub("$('msg').textContent = ''; refresh(); fit();", "$('msg').textContent = ''; st().seen = true; save(); refresh(); fit();")
sub('<button id="undo">撤销 (U)</button><button id="del">删掉重描 (Delete)</button>',
    '<button id="undo">撤销 (U)</button><button id="del">删掉重描 (Delete)</button><button id="restore">恢复预描 (R)</button>')
sub("else if(n==='hide')", "else if(n==='restore') setPoly(it().ai.map(q => q.slice()));\n  else if(n==='hide')")
sub("['undo','del','hide',", "['undo','del','restore','hide',")
sub("h:'hide', ", "h:'hide', r:'restore', ")
sub("const first = D.findIndex(d => !state[d.id].poly); go(first < 0 ? 0 : first);",
    "const first = D.findIndex(d => !state[d.id].seen); go(first < 0 ? 0 : first);")
sub("for(const id in s.items) if(state[id] && s.items[id].poly) Object.assign(state[id], s.items[id]);",
    "for(const id in s.items) if(state[id]) Object.assign(state[id], s.items[id]);")
a = t.index('<h2>描什么</h2>')
b = t.index('</aside>')
t = t[:a] + """<h2>检查什么</h2>
    <ol>
      <li>橙色轮廓是 AI 只看这张图描的。它应当贴着液滴干燥印迹的<b>最外沿</b>，边缘的深色圈和沉积链在轮廓里面，基底上的灰尘、划痕在外面。</li>
      <li>没问题就按 N 看下一张。</li>
      <li>有明显偏差就直接沿边缘重描一圈，新的会替换旧的；按 R 可以恢复 AI 原来的轮廓。</li>
      <li>放大看边缘：双指捏合或按住 <kbd>⌘</kbd> 滚动缩放，双指滚动平移，按 0 回到整图；按 H 暂时隐藏轮廓。</li>
      <li>50 张都看完后点“导出结果”，然后告诉我一声。</li>
    </ol>
  """ + t[b:]
sub("a.download = `液滴手描_", "a.download = `液滴审核_")
(D / '液滴审核.html').write_text(t)
print('review page for', len(data['items']), 'droplets ->', D / '液滴审核.html')
