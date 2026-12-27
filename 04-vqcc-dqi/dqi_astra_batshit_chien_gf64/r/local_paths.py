# SPDX-License-Identifier: Apache-2.0
"""Use bundled compiler sources on extraction. Official files remain external."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
def find_project():
    if os.environ.get('DQI_PROJECT'):
        return Path(os.environ['DQI_PROJECT']).resolve()
    for folder in ROOT.parents:
        if (folder/'data/official/verifiers/dqi/verify_submission_dqi.py').is_file():return folder
    raise FileNotFoundError("Set DQI_PROJECT to the directory containing data/official and the WSL .venv")
PROJECT=find_project()
REPOS=ROOT/'vendor' if (ROOT/'vendor').is_dir() else PROJECT.parent/'00-alphaevolve-arena/research/sota_repos'
