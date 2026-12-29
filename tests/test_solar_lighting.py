import unittest

import pandas as pd

from experimentation.solar_lighting import classify_lighting, relabel_results


class SolarLightingTests(unittest.TestCase):
    def test_lighting_windows(self):
        row = dict(lighting="sunset", sun_elev=-1, capture_time="2024-06-01T12:00:00+00:00",
                   center_lat=45, center_lon=-120)
        self.assertEqual(classify_lighting(row), "sunrise/sunset")
        self.assertEqual(classify_lighting(dict(row, sun_elev=5)), "sunrise/sunset")
        self.assertEqual(classify_lighting(dict(row, sun_elev=-1.1)), "night")
        self.assertEqual(classify_lighting(dict(row, sun_elev=5.1)), "low sun")
        self.assertEqual(classify_lighting(dict(row, lighting="night")), "night")
        self.assertEqual(classify_lighting(dict(row, lighting="twilight")), "night")
        self.assertEqual(classify_lighting(dict(row, lighting="sunrise")), "sunrise/sunset")

    def test_relabel_preserves_source_and_outcomes(self):
        results = pd.DataFrame([dict(lens="FOUND", query_id="q", lighting="sunset", outcome="no fix")])
        rows = [dict(lens="FOUND", query_id="q", lighting="sunset", sun_elev=-3)]
        result = relabel_results(results, rows)
        self.assertEqual(result.iloc[0]["lighting"], "night")
        self.assertEqual(result.iloc[0]["source_lighting"], "sunset")
        self.assertEqual(result.iloc[0]["outcome"], "no fix")
        self.assertEqual(results.iloc[0]["lighting"], "sunset")
        with self.assertRaises(ValueError):
            relabel_results(results, [])
