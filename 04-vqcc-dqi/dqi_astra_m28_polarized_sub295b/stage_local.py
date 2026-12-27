# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
from changes import endnode
from cache_text import build
build()
shutil.copytree('tmp/pre','stack/code',dirs_exist_ok=True)
endnode(Path('stack'))

