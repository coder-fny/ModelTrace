import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from model_trace.pipeline import main, check_streams, finish


def row(stream, name):
    return dict(stream=stream, name=name, core="AI", op="test", input=["4,8"], output=["4"])


class PipelineTest(unittest.TestCase):
    def test_stream_order_and_visible_shape(self):
        a, b, c = row(1, "a"), row(2, "b"), row(1, "c")
        graph = dict(timing_source="capture", nodes=[dict(operator_id="x", stream=r["stream"], device=r) for r in (b, a, c)])
        self.assertEqual(check_streams([a, b, c], graph)["differences"], [])
        self.assertTrue(check_streams([c, b, a], graph)["differences"])
        self.assertTrue(check_streams([dict(a, input=None), b, c], graph)["differences"])
        graph["timing_source"] = "baseline"
        with self.assertRaises(ValueError):
            check_streams([a, b, c], graph)

    def test_separate_runners_publish_only_pair(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "result"
            serve = Path(tmp) / "serve"
            serve.write_text("vllm serve fake")
            def invoke(cmd, env, **kwargs):
                self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "0")
                if "model_trace.vendor" in cmd:
                    (Path(cmd[-1]) / "native_plan.json").write_text("{}")
                else:
                    folder = Path(cmd[cmd.index("--artifacts")+1])
                    folder.mkdir()
                    if "--audit" in cmd:
                        self.assertEqual(cmd[cmd.index("--audit")+1], "off")
                        (folder / "trace.json").write_bytes(b'[{"ts":123}]\n')
                    else:
                        (folder / "dispatch.json").write_text(json.dumps(dict(
                            phase="prefill", tokens=4, query_len=128, scheduled_tokens=512, weights="dummy")))
                        (folder / "trace_view.json").write_text(json.dumps(dict(traceEvents=[dict(ts=42)])))
                        (folder / "execution_graph.json").write_text(json.dumps(dict(device_graph=dict(
                            timing_source="capture", nodes=[dict(operator_id="x", stream=1, device=row(1, "a"))]))))
                return SimpleNamespace(returncode=0)
            with patch("model_trace.pipeline.subprocess.run", side_effect=invoke), patch(
                    "model_trace.pipeline.device_rows", return_value=[row(1, "a")]):
                main(["--serve-file", str(serve), "--output", str(root), "--verify", "--separate-runners", "--capture-timing"])
            self.assertEqual({f.name for f in root.iterdir()}, {"trace_view.json", "execution_graph.json"})
            trace = json.loads((root / "trace_view.json").read_bytes())
            self.assertEqual(trace["traceEvents"], [{"ts": 42}])
            self.assertEqual(trace["verification"]["differences"], [])
            self.assertEqual(json.loads((root / "execution_graph.json").read_bytes())["device_graph"]["timing_source"],
                             "capture")

    def test_reject_mismatch_before_publication(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            graph = dict(timing_source="capture", nodes=[dict(operator_id="x", stream=1, device=row(1,"a"))])
            (folder / "execution_graph.json").write_text(json.dumps(dict(device_graph=graph)))
            with patch("model_trace.pipeline.device_rows", return_value=[row(1,"other")]), self.assertRaises(ValueError):
                finish(folder, folder, folder/"out", verify=True)
            self.assertFalse((folder/"out").exists())

    def test_shared_runner(self):
        from model_trace.engine.runner import capture_series
        from time import perf_counter
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root, last=perf_counter(), times={}, tokens=1,
                                   scenario={"pod": {"calls": 0}}, delegates=set(), allocations=None)
            runner = SimpleNamespace(execute_model_state=None)
            cache = object()
            steps = []

            def forward(step, cfg, worker, pool, delegates, exchanges):
                self.assertIs(worker, runner)
                self.assertIs(pool, cache)
                self.assertIsNone(worker.execute_model_state)
                self.assertFalse(exchanges)
                self.assertEqual(step.scenario["pod"]["calls"], 0)
                step.scenario["pod"]["calls"] += 1
                worker.execute_model_state = object()
                exchanges.append(1)
                steps.append((step.audit, step.discover_native, bool(step.native_plan), step.finished_requests))

            with patch("model_trace.engine.runner.capture", side_effect=forward), patch(
                    "model_trace.graph.correlation.load_case", return_value={}), patch(
                    "model_trace.vendor.plan", return_value={"ops.fn": ["kernel"]}), patch(
                    "model_trace.engine.runner.stage_requests", return_value={"staging-0"}) as stage:
                capture_series(args, None, runner, cache, [])
            stage.assert_called_once()
            self.assertEqual(stage.call_args.args[-1], {"discovery-0"})
            self.assertEqual(steps, [(None, True, False, set()), ("off", False, False, {"staging-0"}),
                                     (None, False, True, {"baseline-0"})])
            info = json.loads((root / "series.json").read_text())
            self.assertEqual(list(info["forwards"]), ["discovery", "baseline", "capture"])
            self.assertTrue(all(set(item) == {"seconds", "finished", "timing"}
                                for item in info["forwards"].values()))

    def test_prefill_one_worker_without_orphans(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            serve = Path(tmp) / "serve"
            serve.write_text("vllm serve fake")
            def invoke(cmd, **kwargs):
                self.assertIn("--series", cmd)
                base = Path(cmd[cmd.index("--artifacts")+1])
                folder = base / "discovery"
                folder.mkdir(parents=True)
                (base / "baseline").mkdir()
                (base / "baseline/trace.json").write_text("[]")
                (base / "series.json").write_text(json.dumps({"forwards": {"baseline": {}, "discovery": {}}}))
                (folder / "native_plan.json").write_text("{}")
                (folder / "dispatch.json").write_text(json.dumps(dict(
                    phase="prefill", tokens=4, query_len=128, scheduled_tokens=512, weights="dummy")))
                (folder / "trace_view.json").write_text(json.dumps(dict(traceEvents=[dict(ts=17)])))
                (folder / "execution_graph.json").write_text(json.dumps(dict(device_graph=dict(
                    timing_source="capture", nodes=[dict(operator_id="x", stream=1, device=row(1, "a"))]))))
                return SimpleNamespace(returncode=0)

            device = dict(timing_source="profiling.json", nodes=[])
            with patch("model_trace.fusion.align", return_value=({"traceEvents": []}, device)) as fusion, patch(
                    "model_trace.pipeline.subprocess.run", side_effect=invoke) as proc, patch(
                    "model_trace.pipeline.device_rows", return_value=[row(1, "a")]):
                main(["--serve-file", str(serve), "--output", str(root), "--verify"])
            proc.assert_called_once()
            base = Path(proc.call_args.args[0][-1])
            fusion.assert_called_once_with(base/"discovery", base/"baseline", base/"baseline/trace.json")
            self.assertFalse(base.exists())
            self.assertEqual({f.name for f in root.iterdir()}, {"trace_view.json", "execution_graph.json"})
            self.assertEqual(json.loads((root/"execution_graph.json").read_bytes())["device_graph"], device)
