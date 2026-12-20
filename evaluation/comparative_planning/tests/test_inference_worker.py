import multiprocessing as mp
import os
from types import SimpleNamespace
from threading import Thread

import numpy as np
import pytest

from evaluation.comparative_planning.inference_worker import RuntimeProxy, _serve, receive


class FakeRuntime:
    def __init__(self):
        import torch
        self.device = torch.device('cpu')
        self.model = SimpleNamespace(
            vehicle_model=SimpleNamespace(kind='koopman_k2', koopman=SimpleNamespace(fuel_enabled=True)),
            ctrl_cfg=SimpleNamespace(horizon_steps=40, dt=.1),
            anchor_manager=SimpleNamespace(runtime_kind='a0', last_scores=None))
        self._control_delegate = SimpleNamespace(reset=lambda: None)
        self.calls = 0

    def infer(self, features, **kwargs):
        if features.get('fail', False):
            raise ValueError('synthetic inference failure')
        self.calls += 1
        return {'control': features['values'] * 2, 'call': self.calls}


def _request(connection, metadata, queue):
    proxy = RuntimeProxy(connection, metadata)
    output = proxy.infer({'values': np.array([1., 2.])})
    queue.put((os.getpid(), output))


def test_one_model_serves_isolated_episode_processes(monkeypatch):
    from evaluation.comparative_planning import inference_worker as module
    loads = []
    def factory(*args):
        loads.append(1)
        return FakeRuntime()
    monkeypatch.setattr(module, '_create_runtime', factory)
    ctx = mp.get_context('spawn')
    client, server = ctx.Pipe()
    thread = Thread(target=_serve, args=(server, 'trace_k2_fuel', '', '', '', True))
    thread.start()
    metadata = receive(client)
    results = []
    try:
        for _ in range(2):
            client.send(('reset', None))
            assert receive(client) is None
            queue = ctx.Queue()
            process = ctx.Process(target=_request, args=(client, metadata, queue))
            process.start()
            process.join(30)
            assert process.exitcode == 0
            results.append(queue.get(timeout=5))
            queue.close()
            queue.join_thread()
    finally:
        client.send(('stop', None))
        thread.join(10)
        client.close()
    assert loads == [1]
    assert results[0][0] != results[1][0]
    assert [r[1]['call'] for r in results] == [1, 2]
    for _, result in results:
        np.testing.assert_array_equal(result['control'], [2., 4.])
        assert result['planning_latency_ms'] >= 0
    assert not thread.is_alive()


def test_inference_error_propagates(monkeypatch):
    from evaluation.comparative_planning import inference_worker as module
    monkeypatch.setattr(module, '_create_runtime', lambda *args: FakeRuntime())
    client, server = mp.Pipe()
    thread = Thread(target=_serve, args=(server, 'trace_k2_fuel', '', '', '', True))
    thread.start()
    metadata = receive(client)
    try:
        with pytest.raises(RuntimeError, match='synthetic inference failure'):
            RuntimeProxy(client, metadata).infer({'fail': True})
    finally:
        thread.join(10)
        client.close()
    assert not thread.is_alive()


def test_group_initialization_failure_propagates_and_releases_process():
    from evaluation.comparative_planning.inference_worker import inference_group
    before = {process.pid for process in mp.active_children()}
    with pytest.raises(RuntimeError, match='nonexistent_checkpoint.pt'):
        with inference_group('trace_k2_fuel', 'configs/train/fuel_ablation/k2_fuel.yaml',
                             'nonexistent_checkpoint.pt', 'configs/projection/jtp.yaml', True):
            pytest.fail('Missing checkpoint must fail before an episode starts')
    assert {process.pid for process in mp.active_children()} == before
