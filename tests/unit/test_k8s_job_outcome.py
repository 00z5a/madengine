"""When a Kubernetes Job counts as finished, and how.

A Job's pod counters say less than they seem: `succeeded` is non-zero once ONE pod
of a multi-pod Job finishes, and `failed` is non-zero while retries are still to
come. The Job's own conditions say when it is done.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from madengine.deployment import kubernetes as k8s_deployment
from madengine.deployment.base import DeploymentStatus
from madengine.deployment.kubernetes import job_finished_failed, job_finished_successfully


def _job(conditions=(), succeeded=0, failed=0, completions=2):
    conds = [SimpleNamespace(type=t, status="True") for t in conditions]
    return SimpleNamespace(status=SimpleNamespace(conditions=conds, succeeded=succeeded, failed=failed),
                           spec=SimpleNamespace(completions=completions))


class TestJobOutcome:
    def test_one_finished_pod_of_two_is_not_success(self):
        assert not job_finished_successfully(_job(succeeded=1))
        assert job_finished_successfully(_job(succeeded=2))

    def test_conditions_decide(self):
        assert job_finished_successfully(_job(["Complete"], succeeded=1))
        assert job_finished_failed(_job(["Failed"], failed=1))

    def test_a_failed_pod_is_not_a_failed_job(self):
        # Retries under backoffLimit are still to come until the Failed condition.
        assert not job_finished_failed(_job(failed=1))


def test_collector_pod_names_are_valid_and_distinct():
    import re

    from madengine.deployment.k8s_results import collector_pod_name

    a = collector_pod_name("madengine-vllm-multinode-pyt-vllm-kimi-k3-mi300x-pp2xtp8")
    b = collector_pod_name("madengine-vllm-disagg-pyt-vllm-disagg-mori-deepseek-v3")
    for n in (a, b, collector_pod_name("madengine-x.y")):
        assert re.match(r"^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$", n) and len(n) <= 63, n
    assert a != b
    assert collector_pod_name("madengine-m") == collector_pod_name("madengine-m")


@pytest.mark.parametrize(
    "polls",
    [
        # One new line per poll.
        ["l0\n", "l0\nl1\n", "l0\nl1\nl2\n", "l0\nl1\nl2\n"],
        # More than 100 lines are there before the first poll.
        ["".join(f"l{i}\n" for i in range(n)) for n in (250, 251, 260, 260)],
        # Polls that land in the middle of a line, and no newline at the end.
        [
            "l0\nl",
            "l0\nl1\nl2 is lo",
            "l0\nl1\nl2 is long\nl3",
            "l0\nl1\nl2 is long\nl3",
        ],
    ],
    ids=["line-per-poll", "long-backlog", "partial-lines"],
)
@pytest.mark.parametrize(
    "condition, expected",
    [("Complete", DeploymentStatus.SUCCESS), ("Failed", DeploymentStatus.FAILED)],
)
def test_live_logs_print_every_line_once(
    monkeypatch, capsys, polls, condition, expected
):
    monkeypatch.setattr(k8s_deployment.time, "sleep", lambda _s: None)
    logs = iter(polls)

    def read_log(tail_lines=None, **_kwargs):
        lines = next(logs).splitlines(keepends=True)
        if tail_lines:
            lines = lines[-tail_lines:]
        return SimpleNamespace(data="".join(lines).encode())

    deployment = object.__new__(k8s_deployment.KubernetesDeployment)
    deployment.namespace = "default"
    deployment.console = MagicMock()
    deployment._print_pod_logs_on_failure = MagicMock()
    deployment.batch_v1 = MagicMock()
    deployment.batch_v1.read_namespaced_job_status.side_effect = [
        _job() for _ in polls[:-1]
    ] + [_job([condition], succeeded=2)]
    deployment.core_v1 = MagicMock()
    deployment.core_v1.read_namespaced_pod_log.side_effect = read_log

    assert deployment._monitor_with_live_logs("job").status == expected
    assert capsys.readouterr().out.splitlines() == polls[-1].splitlines()
