# Burst TTFT candidate: same-session T4 comparison of baseline, patched exact, hybrid and candidate.
# Prerequisite: engine/slot_release.py, scripts/burst_candidate_benchmark.py and
# scripts/pressure_scheduler_experiment.py are pushed to the repo, then `git -C /content/repo pull`.
import os, shutil, subprocess as sp, sys
from pathlib import Path

gpu = sp.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
assert gpu == 'Tesla T4', f'BLOCKED: a Tesla T4 is required (got {gpu!r}); timing results stay pending.'

src = Path('/content/repo')
if not src.exists():
    sp.run(['git', 'clone', 'https://github.com/sabertooth-123/timepass.git', str(src)], check=True)
work = Path('/content/burst_candidate_repo')            # isolated copy: the repo itself is not modified
shutil.rmtree(work, ignore_errors=True)
shutil.copytree(src, work, ignore=shutil.ignore_patterns('.git', '__pycache__'))

exact = work / 'engine/exact.py'                       # same KV-head fix as the scored isolated checkout
text = exact.read_text()
if 'head_stride = n_rep if k.shape[1] == q.shape[1] else 1' not in text:
    old = ('            ki = k[i:i + 1, ::n_rep, -keep:, :].contiguous()  # undo repeat_kv, drop padding\n'
           '            vi = v[i:i + 1, ::n_rep, -keep:, :].contiguous()')
    assert text.count(old) == 1 and text.count('        outs = []') == 1, 'unexpected engine/exact.py'
    text = text.replace(old, '            ki = k[i:i + 1, ::head_stride, -keep:, :].contiguous()\n'
                             '            vi = v[i:i + 1, ::head_stride, -keep:, :].contiguous()')
    text = text.replace('        outs = []', '        # Transformers expands KV for masked SDPA and keeps native heads for GQA.\n'
                                            '        head_stride = n_rep if k.shape[1] == q.shape[1] else 1\n'
                                            '        outs = []')
    exact.write_text(text)
    print('applied exact KV-head fix in the isolated copy')
for f in ['engine/slot_release.py', 'scripts/burst_candidate_benchmark.py', 'scripts/pressure_scheduler_experiment.py',
          'data/public-workloads.json', 'data/prepare_inputs.py']:
    assert (work / f).is_file(), f'missing {f}: push it to the repo and pull first'

venv = Path('/content/pinned_venv')                    # same pinned stack as the saved hybrid run
py = venv / 'bin/python'
if not py.exists():
    sp.run([sys.executable, '-m', 'venv', str(venv)], check=True)
    sp.run([str(py), '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--extra-index-url',
            'https://download.pytorch.org/whl/cu126', 'torch==2.12.0+cu126', 'transformers==5.15.1'], check=True)
print(sp.check_output([str(py), '-c', 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))'], text=True))

out = Path('/content/burst_candidate_results.json')
log = Path('/content/burst_candidate.log')
env = dict(os.environ, HF_HOME='/content/pressure_hf_cache', PYTHONDONTWRITEBYTECODE='1')
cmd = [str(py), '-u', 'scripts/burst_candidate_benchmark.py', '--output', str(out), '--resume']
with log.open('a') as f, sp.Popen(cmd, cwd=work, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True) as p:
    for line in p.stdout:
        f.write(line)
        if line.startswith(('ENV', 'PREFLIGHT', 'PROFILE', 'TRIAL', 'SCORES', 'PUBLIC_TOTAL', 'SEEDED', 'VERDICT', 'BLOCKED', 'Traceback', '  File', 'Error', 'SystemExit')) or 'Error' in line:
            print(line, end='')
print('exit code', p.returncode, '| raw results:', out)
if Path('/content/drive/MyDrive').is_dir():
    shutil.copy(out, '/content/drive/MyDrive/two_clocks/burst_candidate_results.json')
    print('copied to Drive')
