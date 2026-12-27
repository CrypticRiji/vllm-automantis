import unittest

from vllm_automantis import AutoMantisController, parse_prometheus


class ControllerTests(unittest.TestCase):
    def test_prometheus_parse_and_percent_normalization(self):
        metrics = parse_prometheus("""# HELP sample
vllm:generation_tokens_total{engine="0"} 10
vllm:generation_tokens_total{engine="1"} 20
vllm:num_preemptions_total 2
vllm:gpu_cache_usage_perc 72.5
""")
        self.assertEqual(metrics["generation_tokens_total"], 30)
        ctl = AutoMantisController()
        decision = ctl.update_metrics(metrics, now=1)
        self.assertAlmostEqual(decision.kv_cache, 0.725)

    def test_kv_high_fast_decrease(self):
        ctl = AutoMantisController(initial_concurrency=20, cooldown_s=10)
        d = ctl.update_metrics({"generation_tokens_total": 0, "num_preemptions_total": 0,
                                "gpu_cache_usage_perc": .86}, now=1)
        self.assertTrue(d.changed)
        self.assertEqual(d.target, 16)
        self.assertEqual(d.reason, "kv_predictive_high")
        self.assertAlmostEqual(d.kv_projected, .86)

    def test_preemption_delta_fast_decrease(self):
        ctl = AutoMantisController(initial_concurrency=20, cooldown_s=10)
        ctl.update_metrics({"generation_tokens_total": 0, "num_preemptions_total": 4,
                            "gpu_cache_usage_perc": .4}, now=1)
        d = ctl.update_metrics({"generation_tokens_total": 10, "num_preemptions_total": 5,
                                "gpu_cache_usage_perc": .4}, now=2)
        self.assertEqual(d.preemptions_delta, 1)
        self.assertEqual(d.target, 15)

    def test_recovery_cooldown_blocks_scale_up_after_emergency(self):
        ctl = AutoMantisController(initial_concurrency=20, cooldown_s=10)
        ctl.update_metrics({"generation_tokens_total": 0, "num_preemptions_total": 0,
                            "gpu_cache_usage_perc": .86}, now=1)
        ctl.update_metrics({"generation_tokens_total": 1, "num_preemptions_total": 1,
                            "gpu_cache_usage_perc": .5}, now=2)
        d = ctl.update_metrics({"generation_tokens_total": 3, "num_preemptions_total": 1,
                                "gpu_cache_usage_perc": .5}, now=12)
        self.assertEqual(d.target, 12)
        self.assertEqual(d.reason, "hold")

    def test_fixed_generation_thresholds(self):
        ctl = AutoMantisController(initial_concurrency=10, gen_tok_high=490, gen_tok_low=430,
                                   cooldown_s=0)
        ctl.update_metrics({"generation_tokens_total": 0, "num_preemptions_total": 0,
                            "gpu_cache_usage_perc": .5}, now=0)
        d = ctl.update_metrics({"generation_tokens_total": 500, "num_preemptions_total": 0,
                                "gpu_cache_usage_perc": .5}, now=1)
        self.assertEqual(d.target, 12)
        self.assertEqual(d.gen_tok_high, 490)

    def test_learned_thresholds(self):
        ctl = AutoMantisController()
        ctl.update_metrics({"generation_tokens_total": 100, "num_preemptions_total": 0,
                            "gpu_cache_usage_perc": .5}, now=1)
        d = ctl.update_metrics({"generation_tokens_total": 500, "num_preemptions_total": 0,
                                "gpu_cache_usage_perc": .5}, now=2)
        self.assertEqual(d.stable_peak_tok_s, 400)
        self.assertAlmostEqual(d.gen_tok_high, 360)
        self.assertAlmostEqual(d.gen_tok_low, 312)


if __name__ == "__main__":
    unittest.main()
