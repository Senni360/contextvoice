"""GPU coordination must yield through every configuration in a performance episode."""

import baselines_run as runner


def test_gpu_pause_requires_completion_not_started_marker(tmp_path):
    (tmp_path / "gpu-authorized.json").write_text("{}")
    calls = []

    def advance(seconds):
        calls.append(seconds)
        if len(calls) == 1:
            (tmp_path / "gpu-started.json").write_text("{}")
        else:
            (tmp_path / "gpu-complete.json").write_text("{}")

    assert runner.wait_for_gpu_lane(tmp_path, sleep=advance) >= 0
    assert calls == [1, 1]


def test_gpu_lane_without_authorization_does_not_wait(tmp_path):
    def unexpected_sleep(seconds):
        raise AssertionError("unauthorized episode must not block")

    assert runner.wait_for_gpu_lane(tmp_path, sleep=unexpected_sleep) == 0
