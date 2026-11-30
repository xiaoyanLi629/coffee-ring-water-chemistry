#!/usr/bin/env python
"""Redraw fig_intro with one corrected label ('mask from SEM' -> 'AI-made mask'); all values and images unchanged.
Runs img_figs.py of scripts/rev_figs from its source text; writes only below manuscript_rev/paper/figures_build/.
usage (cwd = revision/work):  python scripts/rev_ms/img_intro_fixer.py
"""
import json, sys, types
from pathlib import Path
sys.dont_write_bytecode = True
FIGS = Path('scripts/rev_figs').resolve()
sys.path.insert(0, str(FIGS))
import img_common as C
NEW = C.REV / 'manuscript_rev/paper/figures_build'
NEW.mkdir(parents=True, exist_ok=True)
C.OUT = NEW                      # figures go to the new folder; C.DATA keeps pointing at the existing img_data (read only)
src = (FIGS / 'img_figs.py').read_text()
assert src.count("'mask from SEM'") == 1
src = src.replace("'mask from SEM'", "'AI-made mask'")
F = types.ModuleType('img_figs_fixed'); F.__file__ = str(FIGS / 'img_figs.py'); sys.modules['img_figs_fixed'] = F
exec(compile(src, F.__file__, 'exec'), F.__dict__)
F.dump = lambda name, obj: (NEW / f'plotted_{name}.json').write_text(json.dumps(obj, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
F.fig_intro(F.INTRO_SID, 'fig_intro')
