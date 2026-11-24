import os
from pathlib import Path

# RAW = the unzipped UK Data Service download for SN 6614 (the folder that has stata/ and mrdoc/ in it)
RAW = Path(os.environ.get("UKHLS_DIR", "./UKDA-6614-stata"))
UKHLS = RAW / "stata" / "stata14_se" / "ukhls"
BHPS = RAW / "stata" / "stata14_se" / "bhps"

# person-level working files go here. Do NOT put this folder under version control.
WORK = Path(os.environ.get("WORK_DIR", "./work"))
OUT = Path("./results")
WORK.mkdir(exist_ok=True, parents=True)
OUT.mkdir(exist_ok=True)

WAVES = "abcdefghijklmno"   # UKHLS waves 1-15
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")   # the bootstrap runs one process per core, so keep BLAS single-threaded
