"""Generic sabyinyo job kernel (T4 x2).

The repo arrives as the private Kaggle dataset mugishaalainpaisible/sabyinyo-code
(uploaded by tools/kaggle_job.sh), not by git clone, so a run uses exactly the
local working tree. No HF token is mounted: this kernel only downloads public
base models and writes results to /kaggle/working/out.

tools/kaggle_job.sh replaces the JOB line below before every push.
"""
import glob
import os
import shutil
import subprocess
import sys

JOB = "jobs/smoke.sh"
STAMP = ""

# Kaggle can attach the PREVIOUS dataset version if the new one was still being
# processed when the kernel was pushed; refuse to run stale code/data.
hits = glob.glob("/kaggle/input/**/eval/code_eval.py", recursive=True)
if not hits:
    raise SystemExit("repo not found under /kaggle/input: " + str(glob.glob("/kaggle/input/**", recursive=True)[:50]))
roots = [os.path.dirname(os.path.dirname(h)) for h in hits]
def _stamp(r):
    try:
        return open(os.path.join(r, "UPLOAD_STAMP")).read().strip()
    except OSError:
        return None
good = [r for r in roots if not STAMP or _stamp(r) == STAMP]
if not good:
    print(f"STALE_DATASET: expected {STAMP}, found {[_stamp(r) for r in roots]}")
    sys.exit(3)
src = good[0]
shutil.copytree(src, "/kaggle/working/repo", dirs_exist_ok=True)
os.chdir("/kaggle/working/repo")
os.makedirs("/kaggle/working/out", exist_ok=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft>=0.13", "nodejs-wheel-binaries>=22.12"], check=True)
# torchvision/torchaudio/torchao are unused by a text model and break peft/transformers
# imports when their builds do not match torch (see kaggle_kernel_finetune/finetune_run.py).
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-c", "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpus', torch.cuda.device_count())"], check=True)

env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/kaggle/working/repo",
       "OUT": "/kaggle/working/out", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
# TypeScript tasks run with `node --experimental-strip-types` (Node >= 22.6).
# Always use the pip-provided Node 22 so the result does not depend on the image.
nbin = subprocess.run([sys.executable, "-c", "import nodejs_wheel, os; print(os.path.join(os.path.dirname(nodejs_wheel.__file__), 'bin'))"],
                      capture_output=True, text=True).stdout.strip()
env["PATH"] = nbin + os.pathsep + env["PATH"]
print("node:", subprocess.run(["node", "--version"], capture_output=True, text=True, env=env).stdout.strip())
r = subprocess.run(["bash", JOB], env=env)
# leave nothing but results in the output tab
shutil.rmtree("/kaggle/working/repo", ignore_errors=True)
sys.exit(r.returncode)
