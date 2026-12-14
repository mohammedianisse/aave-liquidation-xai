# ======================================================================================================
# Phase 4 in Colab: paste each CELL into its own Colab cell and run them in order.
# First: Runtime > Change runtime type > T4 GPU (free).
# ======================================================================================================

# ---------------- CELL 1: setup (run once per Colab session) ----------------
import os, re, shutil
from google.colab import drive, files
drive.mount("/content/drive")
DRIVE = "/content/drive/MyDrive/thesis_aave"
SAVE = f"{DRIVE}/phase4"                       # everything for phase 4 is kept here, so next time nothing needs uploading
WORK = "/content/phase4"
VERSION = 'PHASE4_VERSION = "2026-12-12c"'     # scripts without this line are OLD copies and are never used
os.makedirs(SAVE, exist_ok=True); os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
SCRIPTS = ["llm_explain.py", "faithfulness.py"]
DATA = {"explanations.json": True, "explain_quality.csv": False, "explain_global_seeds.csv": False}   # True = required
PLACES = [WORK, SAVE, DRIVE, "/content"]

def current(path): return os.path.exists(path) and VERSION in open(path, errors="ignore").read()

for f in SCRIPTS:                              # use the first CURRENT copy found; old copies are deleted from the work folder
    src = next((f"{d}/{f}" for d in PLACES if current(f"{d}/{f}")), None)
    if src is None and os.path.exists(f): os.remove(f); print(f"removed OLD copy of {f}")
    elif src and os.path.abspath(src) != os.path.abspath(f): shutil.copy(src, f); print(f"using {f} from {os.path.dirname(src)}")
for f in DATA:
    if not os.path.exists(f):
        src = next((f"{d}/{f}" for d in PLACES[1:] if os.path.exists(f"{d}/{f}")), None)
        if src: shutil.copy(src, f); print(f"found {f} in {os.path.dirname(src)}")

missing = [f for f in SCRIPTS if not current(f)] + [f for f in DATA if not os.path.exists(f)]
opt = [f for f in missing if f in DATA and not DATA[f]]
if opt: print("optional, not found (fine to skip):", ", ".join(opt))
missing = [f for f in missing if f not in opt]
if missing:
    print("\nNot found (or only an OLD version found):", ", ".join(missing))
    print("Click 'Choose files' below and select them from your laptop. Download the scripts again from the thesis thread first.")
    for name, data in files.upload().items():
        clean = re.sub(r" \(\d+\)(?=\.\w+$)", "", name)       # "llm_explain (1).py" -> "llm_explain.py"
        open(clean, "wb").write(data); print("uploaded", clean)
for f in SCRIPTS + list(DATA):                 # keep a copy on Drive for next time (overwrites old ones)
    if os.path.exists(f) and (f not in SCRIPTS or current(f)): shutil.copy(f, f"{SAVE}/{f}")
print()
status = {f: current(f) for f in SCRIPTS} | {f: os.path.exists(f) for f in DATA}
for f, ok in status.items():
    req = f in SCRIPTS or DATA[f]
    print(f"  {'OK     ' if ok else ('MISSING' if req else 'skipped')}  {f}" + ("" if ok or f not in SCRIPTS or not os.path.exists(f) else "  (OLD version)"))
bad = [f for f, ok in status.items() if not ok and (f in SCRIPTS or DATA[f])]
if bad: raise SystemExit(f"STOP: {', '.join(bad)} missing or old. Download the latest from the thread and rerun this cell.")
print("\nReady. Files are in", WORK, "and backed up to", SAVE)

# ---------------- CELL 2: install (usually already installed) ----------------
!pip install -q transformers accelerate
# Optional: keep the 6 GB Qwen download on Drive so later sessions skip the ~40 min download (needs 6.2 GB free on Drive):
# import os; os.environ["HF_HOME"] = "/content/drive/MyDrive/hf_cache"

# ALL outputs below are written straight to Drive (thesis_aave/phase4), so a Colab reset loses nothing
# and an interrupted Qwen run continues where it stopped.

# ---------------- CELL 3: template baseline (no model, seconds) ----------------
%cd /content/phase4
!python llm_explain.py --explanations explanations.json --quality explain_quality.csv --backend template --out /content/drive/MyDrive/thesis_aave/phase4/narr_template.jsonl

# ---------------- CELL 4: Qwen narratives on the GPU (download ~40 min the first time, then ~30 min; rerun if Colab disconnects, it resumes) ----------------
%cd /content/phase4
!python llm_explain.py --backend hf --explanations explanations.json --quality explain_quality.csv --out /content/drive/MyDrive/thesis_aave/phase4/narr_qwen_v2.jsonl
!wc -l /content/drive/MyDrive/thesis_aave/phase4/narr_qwen_v2.jsonl     # must say 100 before you go on

# ---------------- CELL 5: faithfulness + reader test (about 10 min once Qwen is downloaded) ----------------
%cd /content/phase4
!python faithfulness.py --narratives /content/drive/MyDrive/thesis_aave/phase4/narr_template.jsonl /content/drive/MyDrive/thesis_aave/phase4/narr_qwen_v2.jsonl --global explain_global_seeds.csv --simulate --out /content/drive/MyDrive/thesis_aave/phase4/faithfulness
