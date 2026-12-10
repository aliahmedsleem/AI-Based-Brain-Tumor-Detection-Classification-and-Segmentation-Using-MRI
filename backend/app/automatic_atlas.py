"""Automatic experimental cross-modality atlas registration."""
import os
import json
import tempfile
from pathlib import Path
import base64

def localize_current(item, mask):
    import nibabel as nib
    import numpy as np
    from app.register_atlas_affine import register
    from app.anatomical_localization import atlas_overlap
    if not np.any(mask):
        return {"status": "empty_prediction", "regions": [], "lobes": [],
                "coverage_fraction": 0.0, "unmapped_fraction": 0.0,
                "dominant_lobe": None, "dominant_lobe_fraction": 0.0,
                "registration_qa": "not_required_empty_mask"}
    paths = [os.environ.get(k, "") for k in (
        "NEUROSCOPE_ATLAS_TEMPLATE", "NEUROSCOPE_ATLAS_LABELS", "NEUROSCOPE_ATLAS_MAPPING")]
    if not all(p and Path(p).is_file() for p in paths):
        raise ValueError("Configure atlas template, labels and mapping on the server")
    template, labels, mapping = paths
    definitions = json.loads(Path(mapping).read_text(encoding="utf-8-sig"))
    definitions = definitions.get("mapping", definitions)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        subject = root / "subject.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(item["volume"], dtype=np.float32), item["affine"]), subject)
        out = root / "registration"
        qa = register(subject, template, labels, out)
        atlas = nib.as_closest_canonical(nib.load(out / "registered_atlas.nii.gz"))
        if atlas.shape != mask.shape or not np.allclose(atlas.affine, item["affine"], rtol=1e-4, atol=1e-3):
            raise ValueError("Registered atlas grid mismatch")
        result = atlas_overlap(mask, atlas.get_fdata(), definitions)
        result["registration_qa"] = "automatic_unreviewed"
        result["candidate_dominant_lobe"] = result.pop("dominant_lobe", None)
        result["dominant_lobe"] = None
        result["dominant_lobe_fraction"] = 0.0
        result["registration_method"] = "FLAIR to T1 template affine mutual information"
        result["registration_metric"] = qa["metric_value"]
        result["qc_images"] = {plane: "data:image/png;base64," + base64.b64encode((out / info["file"]).read_bytes()).decode("ascii") for plane, info in qa["qc_images"].items()}
        return result
