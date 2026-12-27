import math

import numpy as np
import pytest

from harness.monitor_runtime import (
    DelayedMonitorChannel,
    HumanMonitor,
    MonitorConfig,
    OracleVLMProbe,
    SimOracleMonitor,
    VLMMonitor,
    classify_probs,
    filter_and_resize,
)
from harness.schemas import MonitorReading, MonitorStatus


def make_cfg(**overrides):
    base = dict(
        name="test",
        latency_ms=300.0,
        sample_interval_ms=100.0,
        cameras=["head", "wrist"],
        resolution=(320, 240),
        backend="vlm",
        th_complete=0.65,
        th_abort=0.65,
        th_conf=0.55,
    )
    base.update(overrides)
    return MonitorConfig(**base)


def fake_reading(status=MonitorStatus.CONTINUE, prob=0.5):
    return MonitorReading(
        phase_id=0,
        condition="c",
        sample_time_s=0.0,
        deliver_time_s=0.0,
        status=status,
        prob=prob,
    )


class QueueBackend:
    def __init__(self):
        self.calls = []

    def query(self, frames, until_cond, abort_cond, phase_id, sample_time_s):
        self.calls.append((frames, until_cond, abort_cond, phase_id, sample_time_s))
        return fake_reading()


def test_config_from_dict_and_properties():
    cfg = MonitorConfig.from_dict(
        {
            "name": "monitor_slow_head",
            "latency_ms": 300,
            "sample_interval_ms": 100,
            "cameras": ["head"],
            "resolution": [320, 240],
            "backend": "vlm",
        }
    )
    assert cfg.latency_s == pytest.approx(0.3)
    assert cfg.sample_interval_s == pytest.approx(0.1)
    assert cfg.resolution == (320, 240)
    assert cfg.cameras == ["head"]


def test_classify_probs_priority_and_unknown_band():
    cfg = make_cfg()
    assert classify_probs(0.70, 0.10, 0.70, cfg) is MonitorStatus.COMPLETE
    assert classify_probs(0.10, 0.70, 0.70, cfg) is MonitorStatus.ABORT
    assert classify_probs(0.30, 0.20, 0.30, cfg) is MonitorStatus.UNKNOWN
    assert classify_probs(0.60, 0.10, 0.60, cfg) is MonitorStatus.CONTINUE


def test_delayed_channel_holds_reading_until_latency_elapses():
    backend = QueueBackend()
    ch = DelayedMonitorChannel(backend, make_cfg(latency_ms=300, sample_interval_ms=100))
    ch.start_phase()
    r = ch.maybe_sample(10.0, {"head": np.zeros((10, 10, 3), dtype=np.uint8)}, "cond")
    assert r is not None
    assert r.sample_time_s == pytest.approx(10.0)
    assert r.deliver_time_s == pytest.approx(10.3)
    assert ch.poll(10.299) == []
    ready = ch.poll(10.3)
    assert len(ready) == 1 and ready[0] is r
    assert ch.poll(10.5) == []


def test_delayed_channel_sample_interval_and_phase_isolation():
    backend = QueueBackend()
    ch = DelayedMonitorChannel(backend, make_cfg(latency_ms=300, sample_interval_ms=100))
    p1 = ch.start_phase()
    assert p1 == 1
    r1 = ch.maybe_sample(1.0, {"head": np.zeros((10, 10, 3), dtype=np.uint8)}, "cond")
    assert r1 is not None
    assert ch.maybe_sample(1.05, {"head": np.zeros((10, 10, 3), dtype=np.uint8)}, "cond") is None
    assert ch.maybe_sample(1.1, {"head": np.zeros((10, 10, 3), dtype=np.uint8)}, "cond") is not None
    assert len(backend.calls) == 2
    assert r1.phase_id == 1

    p2 = ch.start_phase()
    assert p2 == 2
    assert ch.inflight == []
    assert ch.poll(100.0) == []  # stale phase-1 inflight was dropped
    r3 = ch.maybe_sample(1.0, {"head": np.zeros((10, 10, 3), dtype=np.uint8)}, "cond")
    assert r3.phase_id == 2


def test_channel_sample_due_visible_and_prefiltered_obs():
    cfg = make_cfg(latency_ms=100, sample_interval_ms=100, cameras=["head"], resolution=(8, 6))
    ch = DelayedMonitorChannel(QueueBackend(), cfg)
    ch.start_phase()
    assert ch.sample_due(0.0) is True
    r = ch.maybe_sample(0.0, {"head": np.zeros((24, 32, 3), dtype=np.uint8)}, "c")
    assert r is not None
    assert ch.sample_due(0.05) is False
    assert ch.sample_due(0.1) is True
    obs = ch.visible({"head": np.zeros((24, 32, 3), dtype=np.uint8), "wrist": np.zeros((24, 32, 3), dtype=np.uint8)})
    assert set(obs) == {"head"} and obs["head"].shape == (6, 8, 3)
    r2 = ch.maybe_sample(0.1, {}, "c", obs=obs)
    assert r2 is not None
    assert ch.backend.calls[-1][0] is obs


def test_filter_and_resize_selects_configured_cameras_only():
    frames = {
        "head": np.zeros((360, 480, 3), dtype=np.uint8),
        "wrist": np.full((360, 480, 3), 200, dtype=np.uint8),
        "front": np.zeros((360, 480, 3), dtype=np.uint8),
    }
    obs = filter_and_resize(frames, ["head", "wrist"], (320, 240))
    assert set(obs) == {"head", "wrist"}
    assert obs["head"].shape == (240, 320, 3)
    assert obs["wrist"].shape == (240, 320, 3)
    assert obs["wrist"].dtype == np.uint8
    assert int(obs["wrist"][0, 0, 0]) == 200


def test_vlm_monitor_status_probabilities_from_logprobs():
    cfg = make_cfg()
    logprobs = {
        "complete_high": {"A": math.log(0.05), "B": math.log(0.90), "C": math.log(0.03), "D": math.log(0.02)},
        "abort_high": {"A": math.log(0.05), "B": math.log(0.05), "C": math.log(0.88), "D": math.log(0.02)},
        "uniform": {k: math.log(0.25) for k in "ABCD"},
    }["complete_high"]
    mon = VLMMonitor(cfg, lambda frames, u, a: logprobs)
    r = mon.query({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "cond", None, 1, 2.0)
    assert r.status is MonitorStatus.COMPLETE
    assert r.prob == pytest.approx(0.90, abs=1e-6)
    assert r.abort_prob == pytest.approx(0.03, abs=1e-6)

    mon_abort = VLMMonitor(cfg, lambda frames, u, a: {"A": math.log(0.05), "B": math.log(0.05), "C": math.log(0.88), "D": math.log(0.02)})
    r = mon_abort.query({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "cond", "abort", 1, 2.0)
    assert r.status is MonitorStatus.ABORT
    assert r.abort_prob == pytest.approx(0.88, abs=1e-6)

    mon_unknown = VLMMonitor(cfg, lambda frames, u, a: {k: math.log(0.25) for k in "ABCD"})
    r = mon_unknown.query({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "cond", None, 1, 2.0)
    assert r.status is MonitorStatus.UNKNOWN


def test_vlm_monitor_rejects_missing_token():
    mon = VLMMonitor(make_cfg(), lambda frames, u, a: {"A": 0.0, "B": 0.0, "C": 0.0})
    with pytest.raises(ValueError):
        mon.query({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "cond", None, 1, 0.0)


def test_sim_oracle_blind_spot_noise_and_abort():
    cfg = make_cfg()
    state = {"truth": (True, 1.0), "abort": (False, -1.0), "vis": 0.0}
    mon = SimOracleMonitor(
        cfg,
        evaluate_fn=lambda cond: state["abort"] if cond == "bad" else state["truth"],
        visibility_fn=lambda cams, cond: state["vis"],
        blind_spot=True,
        noise_std=0.0,
        seed=0,
    )
    frames = {"head": np.zeros((4, 4, 3), dtype=np.uint8)}
    r = mon.query(frames, "good", "bad", 1, 0.0)
    assert r.status is MonitorStatus.UNKNOWN
    state["vis"] = 1.0
    r = mon.query(frames, "good", "bad", 1, 0.0)
    assert r.status is MonitorStatus.COMPLETE and r.prob >= 0.9
    state["truth"] = (False, -1.0)
    state["abort"] = (True, 1.0)
    r = mon.query(frames, "good", "bad", 1, 0.0)
    assert r.status is MonitorStatus.ABORT and r.abort_prob >= 0.9

    noisy = SimOracleMonitor(
        cfg,
        evaluate_fn=lambda cond: (False, -1.0),
        visibility_fn=lambda cams, cond: 1.0,
        blind_spot=False,
        noise_std=1.0,
        seed=0,
    )
    r = noisy.query(frames, "good", None, 1, 0.0)
    assert r.status is MonitorStatus.COMPLETE  # certain flip at noise_std=1.0


def test_oracle_vlm_probe_is_confident_when_visible_and_unknown_when_blind():
    probe_vis = OracleVLMProbe(
        evaluate_fn=lambda cond: (True, 1.0),
        visibility_fn=lambda cams, cond: 1.0,
        seed=0,
        logit_noise=0.0,
    )
    lp = probe_vis({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "good", None)
    probs = {k: math.exp(v) for k, v in lp.items()}
    assert probs["B"] > 0.65
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)

    probe_blind = OracleVLMProbe(
        evaluate_fn=lambda cond: (True, 1.0),
        visibility_fn=lambda cams, cond: 0.0,
        seed=0,
        logit_noise=0.0,
    )
    lp = probe_blind({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "good", None)
    probs = {k: math.exp(v) for k, v in lp.items()}
    assert max(probs.values()) < 0.55

    probe_unknown = OracleVLMProbe(
        evaluate_fn=lambda cond: (None, 0.0),
        visibility_fn=lambda cams, cond: 1.0,
        seed=0,
        logit_noise=0.0,
    )
    lp = probe_unknown({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "weird", None)
    probs = {k: math.exp(v) for k, v in lp.items()}
    assert max(probs.values()) < 0.55


def test_human_monitor_uses_injected_input_and_rejects_garbage():
    seen = {}

    def input_fn(frames, until_cond, abort_cond):
        seen["until"] = until_cond
        seen["abort"] = abort_cond
        return "complete"

    mon = HumanMonitor(make_cfg(), input_fn=input_fn)
    r = mon.query({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "cond", "bad", 1, 0.0)
    assert r.status is MonitorStatus.COMPLETE and r.raw_output == "human"
    assert seen == {"until": "cond", "abort": "bad"}

    mon_u = HumanMonitor(make_cfg(), input_fn=lambda frames, u, a: MonitorStatus.UNKNOWN)
    assert mon_u.query({}, "cond", None, 1, 0.0).status is MonitorStatus.UNKNOWN

    mon_bad = HumanMonitor(make_cfg(), input_fn=lambda frames, u, a: "banana")
    with pytest.raises(ValueError):
        mon_bad.query({}, "cond", None, 1, 0.0)
