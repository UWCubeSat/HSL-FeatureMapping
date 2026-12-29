import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import earth_engine_api
import experimentation.query_experiments as query_experiments
import dataset
import position
from experimentation import success_experiments
from geometry import Attitude
from main import Request, run_pipeline, serialize_result


class ExperimentRegressionTests(unittest.TestCase):
    def test_reference_plan_has_day_and_night_land_and_coast(self):
        import pandas as pd

        rows = [{"lens": "FOUND", "frame_id": f"F_{cls}_{i}", "class": cls,
                 "center_lat": 40 + i * .1, "center_lon": -120 + i * .1, "land_frac": .5}
                for cls in ("land", "coast") for i in range(25)]
        with patch.object(dataset, "build_tiles", return_value=(pd.DataFrame(rows), {})), \
             patch.object(dataset, "frames_containing", return_value=(np.array([], int), np.array([], int))):
            plan, _ = dataset.reference_plan("FOUND", np.array([45.]), np.array([-120.]), "mini")
        self.assertTrue(plan.frame_id.is_unique)
        counts = plan.groupby(["lighting", "class"]).size()
        for lighting in ("day", "night"):
            for surface in ("land", "coast"):
                self.assertGreaterEqual(counts[lighting, surface], 25)
        self.assertNotIn("ocean", set(plan["class"]))

    def test_notebook_code_cells_compile(self):
        notebooks = list((Path(__file__).resolve().parents[1] / "experimentation").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 4)
        for path in notebooks:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    source = "".join(cell["source"])
                    compile(source, f"{path.name} cell {index}", "exec")

    def test_acquisition_layout(self):
        self.assertEqual(dataset.REF_LENSES, ("FOUND", "LOST"))
        self.assertEqual(dataset.surface_class(0.5), "coast")
        self.assertEqual(earth_engine_api.ref_meta({
            "lens": "FOUND", "frame_id": "test", "center_lat": 47.,
            "center_lon": -120., "land_frac": 1., "class": "land", "lighting": "day",
        })["projection"], "aeqd")

    def test_parallel_jobs_report_failures(self):
        def worker(job):
            if job["id"] == 2:
                raise ValueError("download failed")

        failures = earth_engine_api.run_download_jobs([{"id": 1}, {"id": 2}], worker, workers=2)
        self.assertEqual(failures, [{"job": {"id": 2}, "error": "download failed"}])

    def test_downloaded_frame_is_readable(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = np.zeros((12, 16, 3), np.uint8)
            image[:, :, 0] = 100
            mask = np.full((12, 16), 255, np.uint8)
            earth_engine_api.save_frame(temporary, "sample", image, mask, {"id": "sample"})
            import cv2
            loaded = cv2.imread(str(Path(temporary) / "sample_rgb.png"))
            np.testing.assert_array_equal(cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB), image)
            self.assertEqual(json.loads((Path(temporary) / "sample.json").read_text())["id"], "sample")

    def test_split_is_disjoint_and_reproducible(self):
        rows = [{"query_id": str(i)} for i in range(20)]
        split = success_experiments.split_evaluation_queries(rows, 42)
        self.assertEqual(split, success_experiments.split_evaluation_queries(rows[::-1], 42))
        flattened = sum(split.values(), [])
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), {r["query_id"] for r in rows})

    def test_saved_position_is_reused_for_challenge_scan(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "index.csv").write_text("query_id,lens\nq1,FOUND\n", encoding="utf-8")
            paths = {"mini": (folder, folder / "archive.zip", folder, folder / "features")}
            saved = {"sift:q1": {"ground_location": None, "confidence_score": 2,
                                  "runner_up_score": 0, "matched_references": [],
                                  "references_checked": 1, "status": "no_fix"}}
            result = position.PositionResult(None, 2, 0, (), 1, "no_fix")
            metadata = {"center_lat": 47., "center_lon": -120., "lens": "FOUND"}
            image = np.zeros((20, 20, 3), np.uint8)
            with patch.dict(dataset.DATASET_PATHS, paths), \
                 patch.object(query_experiments, "fetch_test_query", return_value=(image, image[:, :, 0], metadata)), \
                 patch("position.identify_position", return_value=result) as identify, \
                 patch.object(query_experiments, "rank_reference_candidates", return_value=[]), \
                 patch("geometry.detect_land_patch", return_value=None):
                cases = query_experiments.find_challenging_queries("mini", folder, position_records=saved)
            self.assertEqual(len(cases), 1)
            self.assertEqual(identify.call_count, 1)
            self.assertEqual(cases[0].no_prior.confidence_score, 2)

    def test_pipeline_returns_identified_result(self):
        from geometry import GroundLocation
        result = position.PositionResult(GroundLocation(47., -120.), 50, 0, ("ref",), 1, "identified")
        request = Request(Path("unused.png"), "mini", "FOUND", "day", Attitude.from_xyzw((0, 0, 0, 1)))
        with patch("main._read_query_image", return_value=np.zeros((20, 20, 3), np.uint8)), \
             patch("main.identify_position", return_value=result):
            output = serialize_result(run_pipeline(request, {"feature_dir": Path("unused")}))
        self.assertEqual(output["status"], "identified")
        self.assertEqual(output["ground_location"]["latitude_deg"], 47.)


if __name__ == "__main__":
    unittest.main()


