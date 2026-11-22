"""Generate the notebook's query cache with the demo's single-text CLIP path."""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get(
    "ANON_CLIP_SOURCE",
    "/path/to/Interactive-Personalised-Image-Search",
))
if not (SOURCE / "base/clip_service.py").is_file():
    raise FileNotFoundError(f"CLIPService source not found at {SOURCE}")
os.environ.setdefault("SIMSEARCH_CLIP_MODEL_PATH", str(HERE.parent / "shared/models/ViT-L-14.pt"))
sys.path.insert(0, str(SOURCE))
from base.clip_service import CLIPService  # noqa: E402

queries = json.load(sys.stdin)
service = CLIPService()
if service.model_name != "ViT-L/14":
    raise ValueError("Use the same ViT-L/14 model as the learned matrices")
vectors = np.stack([
    service.text_to_vector(query, normalize=True) for query in queries
])
np.savez_compressed(
    sys.argv[1], queries=np.asarray(queries), vectors=vectors,
    model="ViT-L/14", extractor="CLIPService.text_to_vector",
)
