import json
from pathlib import Path
from web_gaze_tracker.calibration.api import contracts


def test_metadata_exports_exist_and_deps_resolve():
    meta_path = Path(__file__).resolve().parents[1] / "metadata.json"
    meta = json.loads(meta_path.read_text())
    for export_name in meta["exports"]:
        assert hasattr(contracts, export_name), f"Missing export: {export_name}"
    for dep in meta["dependencies"]:
        dep_meta = Path(__file__).resolve().parents[2] / dep / "metadata.json"
        assert dep_meta.exists(), f"Declared dependency domain missing: {dep}"
