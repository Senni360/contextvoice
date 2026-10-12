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


def test_resident_extension_keeps_initial_completion_paused(tmp_path):
    (tmp_path / "gpu-authorized.json").write_text("{}")
    (tmp_path / "resident-extension-authorized.json").write_text("{}")
    marker = tmp_path / "gpu-complete.json"
    marker.write_text('{"status":"partial"}')
    calls = []

    def complete_extension(seconds):
        calls.append(seconds)
        marker.write_text('{"resident_extension_complete":true}')

    runner.wait_for_gpu_lane(tmp_path, sleep=complete_extension)
    assert calls == [1]


def test_explicit_pause_is_honored_until_removed(tmp_path):
    request = tmp_path / "gpu-pause-requested.json"
    request.write_text("{}")
    calls = []

    def release(seconds):
        calls.append(seconds)
        request.unlink()

    runner.wait_for_gpu_lane(tmp_path, sleep=release, pause_request=request)
    assert calls == [1]
