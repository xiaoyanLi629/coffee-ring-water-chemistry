import os
import sys
import pathlib

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


import os as _os
import tempfile as _tempfile
# never let tests read or write the real resized-image cache
_os.environ['COFFEE_PRECACHE'] = _tempfile.mkdtemp(prefix='coffee_precache_test_')
