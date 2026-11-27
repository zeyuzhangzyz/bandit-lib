"""Smoke tests for the HTML dashboard payload generator."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from bandit_lib.data.pipeline import DataPipeline
from bandit_lib.evaluation.web_dashboard import build_demo_payload, write_demo_data_js
from bandit_lib.evaluation.web_server import create_dashboard_server


class TestWebDashboardPayload(unittest.TestCase):
    def test_build_demo_payload_contains_expected_sections(self):
        payload = build_demo_payload(seed=9)
        self.assertIn("environments", payload)
        self.assertIn("pipeline", payload)
        self.assertIn("contextual", payload["environments"])
        self.assertIn("real_data", payload["environments"])
        self.assertIn("mab", payload["environments"])
        self.assertGreater(len(payload["pipeline"]["steps"]), 1)
        self.assertIn("zh", payload["overview"]["title"])
        self.assertIn("en", payload["overview"]["title"])
        geometry = payload["environments"]["contextual"]["scatters"][0]["geometry"]
        self.assertIn("projection_2d", geometry)
        self.assertIn("projection_3d", geometry)
        self.assertIn("pca", geometry["projection_2d"])
        self.assertIn("random", geometry["projection_3d"])
        self.assertGreaterEqual(geometry["default_sample_size"], 1)
        self.assertTrue(geometry["supports_3d"])
        self.assertFalse(payload["environments"]["mab"]["scatters"][0]["geometry"]["supports_3d"])
        self.assertEqual(
            payload["environments"]["mab"]["scatters"][0]["geometry"]["projection_3d"], {}
        )
        self.assertIn("data_source", payload["environments"]["real_data"]["params"])
        data_source = next(
            control
            for control in payload["controls"]["schema"]["real_data"]
            if control["key"] == "data_source"
        )
        self.assertIn("lastfm", data_source["options"])
        self.assertIn("amazon_reviews_2023", data_source["options"])
        self.assertIn("kuairec", data_source["options"])
        self.assertIn("stats", payload["pipeline"]["scatters"][0])
        self.assertIn("sampled_items", payload["pipeline"]["scatters"][0]["stats"])
        # Presets are exposed in the payload
        self.assertIn("presets", payload)
        self.assertIn("single_user", payload["presets"])
        self.assertIn("clustering", payload["presets"])

    def test_build_demo_payload_respects_override_config(self):
        payload = build_demo_payload(
            config={
                "selected_env": "contextual",
                "environments": {
                    "contextual": {"theta_distribution": "sparse"},
                },
            }
        )
        self.assertEqual(payload["controls"]["selected_env"], "contextual")
        self.assertEqual(
            payload["environments"]["contextual"]["params"]["theta_distribution"], "sparse"
        )

    def test_fresh_augmented_protocol_is_selectable_and_visualizable(self):
        payload = build_demo_payload(
            config={
                "selected_env": "contextual",
                "environments": {
                    "contextual": {
                        "preset": "clustering",
                        "n_users": 8,
                        "n_clusters": 2,
                        "total_arms": 8,
                        "n_arms": 4,
                        "dim": 6,
                        "theta_distribution": "augmented_unit_ball",
                        "item_distribution": "augmented_unit_sphere",
                        "candidate_policy": "fresh",
                    }
                },
            }
        )

        story = payload["environments"]["contextual"]
        metrics = {card["label"]: card["value"] for card in story["metrics"]}
        self.assertIn("augmented_unit_sphere", payload["distribution_catalog"])
        self.assertIn("augmented_unit_ball", payload["distribution_catalog"])
        self.assertEqual(metrics["candidate policy"], "fresh")
        self.assertEqual(metrics["item pool"], "fresh per interaction")
        self.assertEqual(story["scatters"][1]["legend"]["0"], "fresh menu")

    def test_write_demo_data_js_creates_browser_assignment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "demo-data.js"
            write_demo_data_js(out, seed=4)
            text = out.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("window.BANDIT_LAB_DATA = "))
            self.assertIn('"overview"', text)


class TestPipelineHistory(unittest.TestCase):
    def test_run_with_history_captures_load_and_transform_steps(self):
        pipe = DataPipeline("synthetic", n_users=12, n_items=24, dim=6, n_clusters=3, seed=2)
        pipe.add_transform("svd_reduce", target_dim=4, seed=2)
        pipe.add_transform("normalize")
        bundle, history = pipe.run_with_history()

        self.assertEqual(bundle.item_features.shape[1], 4)
        self.assertEqual(history[0]["stage"], "load")
        self.assertEqual(history[1]["name"], "svd_reduce")
        self.assertEqual(history[2]["name"], "normalize")
        self.assertEqual(history[-1]["summary"]["item_dim"], 4)


class TestWebDashboardServer(unittest.TestCase):
    def test_server_serves_payload_and_accepts_posted_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            server, url = create_dashboard_server(port=0, storage_root=tmpdir)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path, marker in (
                    ("/", "Bandit Library"),
                    ("/dashboard.html", "Bandit Library Dashboard"),
                    ("/runner.html", "Experiment Runner"),
                    ("/benchmark.html", "评测报告"),
                ):
                    with urlopen(f"{url}{path}") as response:
                        page = response.read().decode("utf-8")
                    self.assertIn(marker, page)
                    if path == "/":
                        self.assertIn('id="home-workflow"', page)
                        self.assertIn('id="home-metrics-title"', page)
                        self.assertIn("一个面向研究与实验的 Python 库", page)
                        self.assertNotIn("构建、运行、理解你的 Bandit 实验", page)
                    if path == "/benchmark.html":
                        self.assertIn("benchmark.css", page)
                        self.assertIn("benchmark.js", page)
                        self.assertIn('id="metric-primer"', page)
                        self.assertIn("arena_index.json", page)
                        self.assertIn("Bandit 实验报告", page)
                        self.assertNotIn("读懂每一次 Bandit 实验", page)
                    if path == "/runner.html":
                        self.assertIn('value="lastfm"', page)
                        self.assertIn('value="amazon_reviews_2023"', page)
                        self.assertIn('value="kuairec"', page)
                        self.assertIn('id="pDataDir"', page)
                        self.assertIn('id="pFeedback"', page)
                        self.assertIn('id="pKCore"', page)
                        self.assertIn('id="pAmazonCategory"', page)
                        self.assertIn('id="pKuaiRecMatrix"', page)

                with urlopen(f"{url}/benchmark.js") as response:
                    benchmark_js = response.read().decode("utf-8")
                self.assertIn("framework_smoke_summary.json", benchmark_js)
                self.assertIn("renderSmokeSummary", benchmark_js)
                self.assertIn("renderMetricChart", benchmark_js)
                self.assertIn("renderArenaIndex", benchmark_js)
                self.assertIn("drawArenaPareto", benchmark_js)
                self.assertIn("evaluationSemanticsPanel", benchmark_js)
                self.assertIn("bandit-evaluation-spec/v1", benchmark_js)

                with urlopen(f"{url}/benchmark.css") as response:
                    benchmark_css = response.read().decode("utf-8")
                self.assertIn(".metric-chart", benchmark_css)
                self.assertIn(".primer-grid", benchmark_css)
                self.assertIn(".arena-pareto-svg", benchmark_css)

                with urlopen(f"{url}/api/health") as response:
                    health = json.loads(response.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertTrue(Path(health["web_root"]).is_dir())

                with urlopen(f"{url}/api/payload") as response:
                    payload = json.loads(response.read().decode("utf-8"))
                self.assertIn("environments", payload)
                self.assertEqual(payload["storage_root"], tmpdir)

                req = Request(
                    f"{url}/api/payload",
                    data=json.dumps(
                        {
                            "selected_env": "contextual",
                            "environments": {"contextual": {"theta_distribution": "uniform"}},
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as response:
                    posted = json.loads(response.read().decode("utf-8"))
                self.assertEqual(
                    posted["environments"]["contextual"]["params"]["theta_distribution"], "uniform"
                )
                with urlopen(f"{url}/api/payload") as response:
                    refreshed = json.loads(response.read().decode("utf-8"))
                self.assertEqual(
                    refreshed["environments"]["contextual"]["params"]["theta_distribution"],
                    "uniform",
                )
                self.assertTrue((Path(tmpdir) / "dashboard" / "current" / "config.json").exists())
                self.assertTrue((Path(tmpdir) / "dashboard" / "current" / "payload.json").exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
