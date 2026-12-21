import json
from pathlib import Path
from web_gaze_tracker.gaze_inference.api import contracts


def test_metadata_exports_exist():
    meta_path = Path(__file__).resolve().parents[1] / "metadata.json"
    meta = json.loads(meta_path.read_text())
    for export_name in meta["exports"]:
        assert hasattr(contracts, export_name), f"Missing export: {export_name}"
