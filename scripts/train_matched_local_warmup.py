"""Server-only entry for the new matching-route local pretraining study."""
import os
from pathlib import Path
import sys
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_matched_local_warmup import make_runner
from scripts.train_protected_local import main
if __name__=='__main__':main(protocol=make_runner())
