"""Read-only publication guard; run from the repository root after committing."""
import subprocess
from pathlib import PurePosixPath

BASE = 'c787f3a4789f5e1efbf81f2e91c750b0f5836cf1'
BRANCH = 'publication/portfolio-source'
BINARY_SUFFIXES = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.tif', '.tiff', '.keras', '.h5', '.hdf5', '.onnx', '.pkl', '.pt', '.pth'}


def git(*args):
    return subprocess.check_output(['git', *args])


assert git('branch', '--show-current').decode().strip() == BRANCH, 'Wrong publication branch'
assert not git('status', '--porcelain'), 'Commit or review local changes first'
assert git('rev-parse', 'origin/main').decode().strip() == BASE, 'Upstream moved; review again before pushing'
original = set(git('rev-list', BASE).decode().splitlines())
current = set(git('rev-list', 'HEAD').decode().splitlines())
assert len(original) == 33 and original <= current, 'Original ancestry was not preserved'
commits = git('rev-list', f'{BASE}..HEAD').decode().splitlines()
assert commits, 'No publication commits'
for commit in commits:
    assert len(git('rev-list', '--parents', '-n', '1', commit).decode().split()) == 2, 'Unexpected merge commit'
    paths = git('diff-tree', '--no-commit-id', '--name-only', '--diff-filter=AM', '-r', '-z', commit).decode().split('\0')
    for path in filter(None, paths):
        assert PurePosixPath(path).suffix.lower() not in BINARY_SUFFIXES, f'New/modified asset in {commit}: {path}'
        content = git('show', f'{commit}:{path}')
        content.decode('utf-8-sig')
        assert b'\0' not in content, f'Unexpected binary content: {path}'
protected = ['holdout_test_set', 'backend/breakhis_mobilenet_improved_model.keras', 'backend/optimal_threshold.txt',
             'backend/training_history.png', 'backend/probability_distribution.png',
             'backend/train.py', 'backend/model_with_finetuning_dataaugmentation.py']
assert not git('diff', BASE, 'HEAD', '--', *protected), 'Protected upstream assets or training changed'
print(f'PASS: {len(commits)} source-publication commit(s); all 33 upstream commits retained; every new/modified file in every new commit is text; protected assets unchanged')
