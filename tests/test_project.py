import json
import unittest
import numpy as np
import pandas as pd
from src.sources import ROOT, RAW
from src.dataset import seasonal_weather
from src.features import COLUMNS, TARGET
from src.modeling.predict import load, forecast, impacts
from src.modeling.evaluate import blocks, scores, evaluate
from src.modeling.train import candidate, RF, TEST_YEAR


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load()
        cls.df = pd.read_csv(ROOT/"data/processed/training.csv")
        cls.dev = cls.df[cls.df.Year < TEST_YEAR]
        cls.test = cls.df[cls.df.Year == TEST_YEAR]
        cls.example = json.loads((ROOT/"examples/farm.json").read_text())

    def test_dates_and_keys(self):
        merged = pd.read_csv(ROOT/"data/interim/merged.csv")
        self.assertTrue(merged.Env.is_unique)
        self.assertEqual(set(merged.Env), set(self.df.Env))
        self.assertTrue((merged.reported <= merged.cutoff).all())
        self.assertTrue((merged.cutoff < merged.harvest).all())
        self.assertTrue(merged.weather_days.eq(90).all())
        self.assertFalse(set(["Year","Env","harvest",TARGET,"plots"]) & set(COLUMNS))

    def test_window_endpoints(self):
        dates = pd.date_range("2022-04-30", periods=92)
        daily = pd.DataFrame(dict(Env="A", Date=dates.strftime("%Y%m%d"), T2M=20,
                                  T2M_MAX=30, RH2M=60, PRECTOTCORR=1))
        daily.loc[[0,91], "PRECTOTCORR"] = 500
        daily.loc[90, "T2M_MAX"] = 33
        trial = pd.DataFrame([dict(Env="A", Year=2022, planted=dates[1])])
        row = seasonal_weather(daily, trial).iloc[0]
        self.assertEqual(row.rain_mm,90)
        self.assertEqual(row.hot_days,1)
        self.assertAlmostEqual(row.late_max_c,30.1)
        with self.assertRaises(ValueError):
            seasonal_weather(pd.concat([daily,daily.head(1)]),trial)

    def test_temporal_validation(self):
        folds = list(blocks(self.dev))
        self.assertEqual([v.Year.min() for _,v in folds],[2019,2020,2021,2022])
        for train,valid in folds:
            self.assertLess(train.Year.max(),valid.Year.min())
            self.assertFalse(set(valid.Env) & set(train.Env))
        with self.assertRaises(ValueError):
            evaluate(candidate(RF),self.test,self.dev)

    def test_trial_aggregation(self):
        raw = pd.read_csv(RAW / "trials.csv.gz")
        means = raw.groupby("Env").Yield_Mg_ha.mean()
        np.testing.assert_allclose(self.df[TARGET],means.loc[self.df.Env])

    def test_imputation_is_training_only(self):
        med = self.bundle[0]["prep"].named_transformers_["numbers"].statistics_
        np.testing.assert_allclose(med,self.dev[COLUMNS[:-1]].median())

    def test_metrics_match_saved_model(self):
        model, info = self.bundle
        result = scores(self.test[TARGET],model.predict(self.test[COLUMNS]))
        for key, value in result.items():
            self.assertAlmostEqual(value,info["test"][key],places=6)
        self.assertEqual(len(self.test),info["test_rows"])

    def test_explanations_add_up(self):
        model, _ = self.bundle
        base, sv = impacts(model,self.test)
        np.testing.assert_allclose(base+sv.sum(axis=1),model.predict(self.test[COLUMNS]),atol=1e-6)

    def test_profiles(self):
        for path in (ROOT/"examples").glob("*.json"):
            result = forecast(json.loads(path.read_text()),self.bundle)
            self.assertTrue(np.isfinite(result["yield_t_ha"]))
            self.assertEqual(len(result["checks"]),2)
            self.assertFalse(result["warnings"])

    def test_reject_invalid_input(self):
        for change in [{"rain_mm":-1},{"ph":15},{"n_ppm":float("nan")},{"hot_days":2.5},
                       {"texture":"mystery"},{"humidity_pct":120},{"hot_days":0,"late_max_c":33}]:
            with self.assertRaises(ValueError):
                forecast({**self.example, **change}, self.bundle)
        self.assertTrue(forecast({**self.example,"ph":4},self.bundle)["warnings"])

    def test_portable_demo(self):
        html=(ROOT/"MaizeDemo.html").read_text(encoding="utf8")
        self.assertNotIn("%%DATA%%",html)
        self.assertNotIn("<script src=",html)
        self.assertIn("data:image/jpeg;base64,",html)
