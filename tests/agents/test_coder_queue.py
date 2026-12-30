"""Persistence and concurrency tests for the Coder task queue."""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from openjarvis.agents.coder_queue import CoderQueue
from openjarvis.agents.manager import AgentManager


@pytest.fixture
def queue(tmp_path):
    path = tmp_path / "agents.db"
    manager = AgentManager(str(path))
    agent = manager.create_agent(name="Coder")
    store = CoderQueue(str(path))
    yield store, agent["id"], path
    store.close()
    manager.close()


def test_fifo_persists_and_only_one_task_is_active(queue):
    store, agent_id, path = queue
    first = store.enqueue(agent_id, "First task")
    second = store.enqueue(agent_id, "Second task")

    active = store.claim_next(agent_id)
    assert active["id"] == first["id"]
    assert store.claim_next(agent_id) is None
    store.close()

    reopened = CoderQueue(str(path))
    try:
        assert [task["id"] for task in reopened.list(agent_id)] == [
            first["id"],
            second["id"],
        ]
        assert reopened.claim_next(agent_id) is None
        reopened.finish(active["id"], active["claim_token"], "prepared")
        assert reopened.claim_next(agent_id)["id"] == second["id"]
    finally:
        reopened.close()


def test_request_key_is_idempotent_but_cannot_replace_description(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "First", request_key="turn-1")
    assert store.enqueue(agent_id, "First", request_key="turn-1")["id"] == task["id"]
    with pytest.raises(ValueError, match="another task"):
        store.enqueue(agent_id, "Different", request_key="turn-1")
    assert len(store.list(agent_id)) == 1


def test_auto_launch_approval_is_bound_and_consumed(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Work", auto_launch_devin=True)
    claim = store.claim_next(agent_id)
    store.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    with pytest.raises(ValueError, match="not approved"):
        store.begin_devin_launch("devin-1", approved_coder_task_id="another")
    assert store.begin_devin_launch(
        "devin-1", approved_coder_task_id=task["id"]
    ) == task["id"]
    store.end_devin_launch(task["id"])
    with pytest.raises(ValueError, match="not approved"):
        store.begin_devin_launch("devin-1", approved_coder_task_id=task["id"])


def test_next_coder_task_waits_until_automatic_launch_is_resolved(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Work", auto_launch_devin=True)
    claim = store.claim_next(agent_id)
    store.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    next_task = store.enqueue(agent_id, "Next")
    assert store.claim_next(agent_id) is None
    store.begin_devin_launch("devin-1", approved_coder_task_id=task["id"])
    assert store.claim_next(agent_id) is None
    store.end_devin_launch(task["id"])
    assert store.claim_next(agent_id)["id"] == next_task["id"]


def test_interrupted_automatic_launch_blocks_the_queue(queue, monkeypatch):
    from openjarvis.agents import coder_queue

    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Work", auto_launch_devin=True)
    claim = store.claim_next(agent_id)
    store.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    store.enqueue(agent_id, "Later")
    monkeypatch.setattr(coder_queue, "_process_start", lambda pid: None)
    store.reconcile(agent_id)
    assert store.get(task["id"])["devin_launch_uncertain"]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="cannot launch"):
        store.begin_devin_launch("devin-1")
    assert store.claim_next(agent_id) is None


def test_queued_cancel_prevents_claim_and_running_cancel_waits_for_worker(queue):
    store, agent_id, _ = queue
    first = store.enqueue(agent_id, "Do not start")
    second = store.enqueue(agent_id, "Stop at a safe point")
    third = store.enqueue(agent_id, "Later")

    assert store.request_cancel(first["id"])["status"] == "cancelled"
    active = store.claim_next(agent_id)
    assert active["id"] == second["id"]
    assert store.request_cancel(second["id"])["status"] == "cancel_requested"
    assert store.request_cancel(second["id"])["status"] == "cancel_requested"
    assert store.claim_next(agent_id) is None
    store.finish(second["id"], active["claim_token"], "cancelled")
    assert store.claim_next(agent_id)["id"] == third["id"]


def test_only_the_claim_owner_can_finish(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Work")
    active = store.claim_next(agent_id)
    with pytest.raises(ValueError, match="claim token"):
        store.finish(task["id"], "wrong", "completed")
    with pytest.raises(ValueError, match="not requested"):
        store.finish(task["id"], active["claim_token"], "cancelled")
    assert store.get(task["id"])["status"] == "running"
    store.finish(task["id"], active["claim_token"], "completed")
    with pytest.raises(ValueError, match="claim token"):
        store.finish(task["id"], active["claim_token"], "completed")


def test_competing_connections_cannot_claim_two_tasks(queue):
    store, agent_id, path = queue
    store.enqueue(agent_id, "First")
    store.enqueue(agent_id, "Second")
    other = CoderQueue(str(path))
    barrier = Barrier(2)

    def claim(current):
        barrier.wait(timeout=5)
        return current.claim_next(agent_id)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(claim, (store, other)))
        assert sum(result is not None for result in results) == 1
        assert [task["status"] for task in store.list(agent_id)] == [
            "running",
            "queued",
        ]
    finally:
        other.close()


def test_cancel_racing_claim_never_starts_a_cancelled_task(queue):
    store, agent_id, path = queue
    task = store.enqueue(agent_id, "Work")
    other = CoderQueue(str(path))
    barrier = Barrier(2)

    def claim():
        barrier.wait(timeout=5)
        return store.claim_next(agent_id)

    def cancel():
        barrier.wait(timeout=5)
        return other.request_cancel(task["id"])

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            claim_future = pool.submit(claim)
            cancel_future = pool.submit(cancel)
            active = claim_future.result()
            cancelled = cancel_future.result()
        if active is None:
            assert cancelled["status"] == "cancelled"
        else:
            assert cancelled["status"] == "cancel_requested"
            assert store.get(task["id"])["claim_token"] == active["claim_token"]
    finally:
        other.close()


def test_rejected_enqueue_does_not_leave_transaction_open(queue):
    store, agent_id, _ = queue
    with pytest.raises(ValueError, match="description"):
        store.enqueue(agent_id, " ")
    with pytest.raises(ValueError, match="request key"):
        store.enqueue(agent_id, "Work", request_key=" ")
    assert store.enqueue(agent_id, "Work")["status"] == "queued"


def test_queue_respects_existing_tick_and_guards_against_stale_takeover(queue):
    store, agent_id, path = queue
    manager = AgentManager(str(path))
    try:
        task = store.enqueue(agent_id, "Work")
        manager.start_tick(agent_id)
        assert store.claim_next(agent_id) is None
        manager.end_tick(agent_id)

        active = store.claim_next(agent_id)
        assert active["id"] == task["id"]
        manager._conn.execute(
            "UPDATE managed_agents SET updated_at = ? WHERE id = ?",
            (time.time() - 1000, agent_id),
        )
        manager._conn.commit()
        with pytest.raises(ValueError, match="Coder task"):
            manager.start_tick(agent_id)
        manager.end_tick(agent_id)
        with pytest.raises(ValueError, match="Coder task"):
            manager.start_tick(agent_id)
        store.finish(task["id"], active["claim_token"], "completed")
        manager.start_tick(agent_id)
        manager.end_tick(agent_id)
    finally:
        manager.close()


def test_delete_waits_for_active_cancellation_and_preserves_task_record(queue):
    store, agent_id, _ = queue
    active = store.enqueue(agent_id, "Running")
    claim = store.claim_next(agent_id)
    requested = store.request_delete(active["id"])
    assert requested["status"] == "cancel_requested"
    assert requested["deleted_at"] is None
    assert len(store.list(agent_id)) == 1
    store.finish(active["id"], claim["claim_token"], "cancelled")
    assert store.list(agent_id) == []
    assert store.get(active["id"])["status"] == "cancelled"
    assert store.request_delete(active["id"])["deleted_at"] is not None


def test_devin_launch_and_cancel_are_serialized(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Prepare")
    claim = store.claim_next(agent_id)
    store.finish(
        task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1"
    )
    assert store.begin_devin_launch("devin-1") == task["id"]
    assert store.request_delete(task["id"])["devin_cancel_requested"] == 1
    with pytest.raises(ValueError, match="launch"):
        store.settle_devin_cancel(task["id"])
    assert store.end_devin_launch(task["id"])["devin_cancel_requested"] == 1
    store.settle_devin_cancel(task["id"])
    assert store.list(agent_id) == []
    with pytest.raises(ValueError, match="cannot launch"):
        store.begin_devin_launch("devin-1")


def test_preparation_links_before_finish_and_cancellation_waits_for_devin(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Prepare")
    claim = store.claim_next(agent_id)
    with pytest.raises(ValueError, match="preparation"):
        store.begin_devin_launch("devin-1")
    store.request_delete(task["id"])
    store.link_devin(task["id"], claim["claim_token"], "devin-1")
    with pytest.raises(ValueError, match="cannot launch"):
        store.begin_devin_launch("devin-1")
    finished = store.finish(task["id"], claim["claim_token"], "cancelled")
    assert finished["devin_task_id"] == "devin-1"
    assert finished["devin_cancel_requested"] == 1
    assert finished["deleted_at"] is None
    assert store.settle_devin_cancel(task["id"])["deleted_at"] is not None


def test_restart_marks_missing_worker_uncertain_without_retry(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "First")
    store.enqueue(agent_id, "Second")
    store.claim_next(agent_id)
    with store._transaction() as conn:
        conn.execute(
            "UPDATE coder_queue SET owner_pid = ?, owner_start = ? WHERE id = ?",
            (999999999, "old", task["id"]),
        )
    store.reconcile(agent_id)
    assert store.get(task["id"])["status"] == "interrupted"
    assert store.claim_next(agent_id) is None
    with pytest.raises(ValueError, match="uncertain"):
        store.request_delete(task["id"])


def test_resolution_requires_worker_gone_and_releases_next_task(queue, monkeypatch):
    from openjarvis.agents import coder_queue

    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "First")
    following = store.enqueue(agent_id, "Second")
    claim = store.claim_next(agent_id)
    store.request_delete(task["id"])
    interrupted = store.interrupt(task["id"], claim["claim_token"], "Unknown outcome")
    assert store.claim_next(agent_id) is None
    with pytest.raises(ValueError, match="still alive"):
        store.resolve_uncertain(task["id"], interrupted["updated_at"])
    monkeypatch.setattr(coder_queue, "_process_start", lambda pid: None)
    resolved = store.resolve_uncertain(task["id"], interrupted["updated_at"])
    assert resolved["status"] == "failed"
    assert "outcome remains unknown" in resolved["result"]
    assert resolved["deleted_at"] is not None
    monkeypatch.undo()
    assert store.claim_next(agent_id)["id"] == following["id"]


def test_resolution_rejects_stale_verification(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Prepare")
    claim = store.claim_next(agent_id)
    store.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    store.begin_devin_launch("devin-1")
    uncertain = store.mark_devin_launch_uncertain(task["id"])
    store.request_cancel(task["id"])
    with pytest.raises(ValueError, match="changed during verification"):
        store.resolve_uncertain(task["id"], uncertain["updated_at"])


def test_restart_marks_only_abandoned_devin_launch_uncertain(queue):
    store, agent_id, _ = queue
    task = store.enqueue(agent_id, "Prepare")
    claim = store.claim_next(agent_id)
    store.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    store.begin_devin_launch("devin-1")
    store.reconcile(agent_id)
    assert not store.get(task["id"])["devin_launch_uncertain"]
    with store._transaction() as conn:
        conn.execute(
            "UPDATE coder_queue SET devin_launch_owner_pid = ?, "
            "devin_launch_owner_start = ? WHERE id = ?",
            (999999999, "old", task["id"]),
        )
    store.reconcile(agent_id)
    assert store.get(task["id"])["devin_launch_uncertain"]
