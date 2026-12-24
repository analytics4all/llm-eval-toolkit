import io
import importlib.util
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from llm_eval_toolkit.statistical import bootstrap_mean_ci, bootstrap_statistic, compare_paired
from llm_eval_toolkit.stat_io import score_columns, rating_matrix
from llm_eval_toolkit.reliability import cohen_kappa, krippendorff_alpha, intraclass_correlation
from llm_eval_toolkit.cli import main


class BootstrapTest(unittest.TestCase):
    def test_repeatability_and_degeneracy(self):
        a = bootstrap_mean_ci([1,2,3,4,5], resamples=500, seed=9)
        b = bootstrap_mean_ci([1,2,3,4,5], resamples=500, seed=9)
        self.assertEqual(a,b)
        self.assertEqual(a["estimate"],3)
        self.assertLess(a["confidence_interval"][0],3)
        self.assertGreater(a["confidence_interval"][1],3)
        self.assertEqual(bootstrap_mean_ci([2,2],resamples=200)["status"],"degenerate")
        self.assertEqual(bootstrap_mean_ci([1],resamples=200)["status"],"not_estimable")
        self.assertIsNone(bootstrap_mean_ci([],resamples=200)["estimate"])

    def test_cluster_estimand(self):
        result = bootstrap_mean_ci([0,0,0,8], clusters=["a","a","a","b"], resamples=200)
        self.assertEqual(result["estimate"],4)
        self.assertEqual(result["raw_observations"],4)
        self.assertEqual(result["independent_units"],2)
        self.assertEqual(result["estimand"],"equal_cluster_mean")

    def test_missing_and_invalid(self):
        for values in ([None,2],[float("nan"),2]):
            with self.assertRaises(ValueError):
                bootstrap_mean_ci(values,resamples=200)
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1,2],resamples=199)
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1,2],clusters=["a"],resamples=200)

    def test_undefined_replicates(self):
        r=bootstrap_statistic([0,1],lambda xs: .5 if len(set(xs))==2 else None,
                              resamples=500,seed=42)
        self.assertEqual(r["status"],"too_many_undefined_resamples")
        self.assertIsNone(r["confidence_interval"])


@unittest.skipUnless(importlib.util.find_spec("scipy"), "requires statistics extra")
class PairedTest(unittest.TestCase):
    def test_scipy_reference(self):
        from scipy.stats import ttest_rel
        b=[2,3,4,4,3,2]
        c=[3,3,4,5,4,2]
        result=compare_paired(b,c,resamples=300)
        target=ttest_rel(c,b)
        self.assertAlmostEqual(result["paired_t"]["t_statistic"],target.statistic)
        self.assertAlmostEqual(result["paired_t"]["p_value_two_sided"],target.pvalue)
        for actual,expected in zip(result["paired_t"]["confidence_interval"],target.confidence_interval()):
            self.assertAlmostEqual(actual,expected)
        self.assertEqual(result["exact_sign_test"]["wins"],3)
        self.assertEqual(result["exact_sign_test"]["ties"],3)

    def test_lower_is_better_and_cluster(self):
        result=compare_paired([4,4,4,4],[3,3,3,5],higher_is_better=False,
                              clusters=["a","a","a","b"],resamples=200)
        self.assertEqual(result["mean_improvement"],0)
        self.assertEqual(result["independent_units"],2)
        self.assertEqual(result["candidate_mean"],4)
        self.assertEqual(result["paired_t"]["df"],1)

    def test_noninferiority_vs_shifted_scipy(self):
        from scipy.stats import ttest_1samp
        d=[-.10,.02,-.04,.00,.1,-.02,.03,-.08]
        result=compare_paired([0]*len(d),d,noninferiority_margin=.25,resamples=500)
        report=result["noninferiority"]
        target=ttest_1samp(d,-.25,alternative="greater")
        self.assertAlmostEqual(report["p_value_one_sided"],target.pvalue)
        self.assertAlmostEqual(report["one_sided_lower_bound"],target.confidence_interval(confidence_level=.95).low)
        self.assertEqual(report["decision"],"demonstrated")
        self.assertEqual(compare_paired([0]*len(d),[x-.5 for x in d],noninferiority_margin=.25,
                                         resamples=200)["noninferiority"]["decision"],"not_demonstrated")

    def test_degenerate_and_margin_validation(self):
        r=compare_paired([1,2,3],[2,3,4],noninferiority_margin=.25,resamples=200)
        self.assertIsNone(r["paired_t"]["p_value_two_sided"])
        self.assertEqual(r["noninferiority"]["decision"],"not_estimable")
        self.assertIsNone(r["noninferiority"]["bootstrap_sensitivity"]["supports_noninferiority"])
        with self.assertRaises(ValueError):
            compare_paired([1,2],[1,2],noninferiority_margin=0,resamples=200)
        with self.assertRaises(ValueError):
            compare_paired([1],[2],resamples=200)
        with self.assertRaises(ValueError):
            compare_paired([1,2],[1],resamples=200)


class ReliabilityTest(unittest.TestCase):
    def test_cohen_manual(self):
        r=cohen_kappa([[1,1],[1,2],[2,2],[2,2],[None,1]])
        self.assertAlmostEqual(r["estimate"],.5)
        self.assertEqual(r["items_scored"],4)
        self.assertEqual(r["exact_agreement"],.75)
        self.assertIsNone(cohen_kappa([[1,1],[1,1]])["estimate"])

    def test_weighted_kappa(self):
        matrix=[[1,1],[2,3],[3,3],[1,2]]
        nominal=cohen_kappa(matrix)["estimate"]
        quadratic=cohen_kappa(matrix,weights="quadratic",categories=[1,2,3])["estimate"]
        self.assertGreater(quadratic,nominal)
        with self.assertRaises(ValueError):
            cohen_kappa(matrix,weights="linear")

    def test_alpha_nominal_manual(self):
        r=krippendorff_alpha([[1,1],[1,2],[2,2],[2,2],[99,None]])
        self.assertAlmostEqual(r["estimate"],1-.25/(30/56))
        self.assertEqual(r["items_scored"],4)
        self.assertEqual(r["ratings_used"],8)

    def test_alpha_ordinal_manual(self):
        r=krippendorff_alpha([[1,2],[2,3],[1,1]],scale="ordinal",categories=[1,2,3])
        self.assertAlmostEqual(r["estimate"],1-(8.5/3)/6)

    def test_alpha_variable_panel_and_interval(self):
        self.assertAlmostEqual(krippendorff_alpha([[1,1,None],[2,2,2],[3,None,3]],scale="interval")["estimate"],1)
        r=krippendorff_alpha([[1,2,1],[2,2,None],[1,None,None]])
        self.assertEqual(r["ratings_used"],5)
        self.assertEqual(r["items_excluded"],1)
        # Unit 1 disagreement = 4 ordered mismatches/(3-1), unit 2 = 0.
        self.assertAlmostEqual(r["observed_disagreement"],2/5)

    def test_icc_perfect_and_bias(self):
        perfect=intraclass_correlation([[1,1],[2,2],[3,3]])
        self.assertTrue(all(abs(x-1)<1e-12 for x in perfect["estimates"].values()))
        biased=intraclass_correlation([[1,2],[2,3],[3,4]])["estimates"]
        self.assertAlmostEqual(biased["icc_2_1"],2/3)
        self.assertAlmostEqual(biased["icc_2_k"],.8)
        self.assertAlmostEqual(biased["icc_3_1"],1)
        self.assertAlmostEqual(biased["icc_3_k"],1)

    def test_icc_missing_negative(self):
        with self.assertRaises(ValueError):
            intraclass_correlation([[1,1],[2,None],[3,3]])
        r=intraclass_correlation([[1,1],[2,None],[3,3]],drop_incomplete=True)
        self.assertEqual(r["items_excluded"],1)
        self.assertLess(intraclass_correlation([[1,3],[2,2],[3,1]])["estimates"]["icc_2_1"],0)

    def test_bootstrap_preserves_panel(self):
        matrix=[[1,1],[2,2],[3,3],[4,4],[5,5]]
        r=cohen_kappa(matrix,resamples=300)
        self.assertEqual(r["bootstrap"]["confidence_interval"],[1,1])
        self.assertEqual(r["bootstrap"]["independent_units"],5)


class CSVTest(unittest.TestCase):
    def test_duplicate_id_and_missing(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"pairs.csv"
            p.write_text("id,human,ai\na,2,3\na,2,4\n")
            with self.assertRaises(ValueError):
                score_columns(p,["human","ai"])
            p.write_text("id,human,ai\na,2,\n")
            with self.assertRaises(ValueError):
                score_columns(p,["human","ai"])

    def test_rating_pivot(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"ratings.csv"
            p.write_text("item_id,rater_id,rating\na,r1,1\na,r2,2\nb,r1,2\n")
            self.assertEqual(rating_matrix(p,numeric=True),([[1.,2.],[2.,None]],["a","b"],["r1","r2"]))

    def test_cli_reliability_and_bootstrap(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"ratings.csv"
            p.write_text("item_id,rater_id,rating\na,r1,1\na,r2,1\nb,r1,2\nb,r2,2\n")
            out=io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["reliability",str(p),"--method","alpha","--resamples","200"]),0)
            self.assertEqual(json.loads(out.getvalue())["estimate"],1)
            q=Path(d)/"scores.csv"
            q.write_text("id,score\na,2\nb,4\n")
            out=io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["bootstrap-ci",str(q),"--column","score","--resamples","200"]),0)
            self.assertEqual(json.loads(out.getvalue())["estimate"],3.)
