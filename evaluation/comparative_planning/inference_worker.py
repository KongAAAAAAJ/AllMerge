"""One model per method/payload group; native environments stay one-shot."""
from contextlib import contextmanager
import multiprocessing as mp
from multiprocessing.connection import wait
from types import SimpleNamespace
import time
import traceback


def receive(connection):
    ok, value = connection.recv()
    if not ok:
        raise RuntimeError(value)
    return value


class RuntimeProxy:
    def __init__(self, connection, metadata):
        self.connection = connection
        self.__dict__.update(metadata)
        self.last_latency_ms = None
        if self.output_space == 'control':
            self._control_delegate = SimpleNamespace(model=self.model)

    def infer(self, features, **kwargs):
        self.connection.send(('infer', (features, kwargs)))
        output = receive(self.connection)
        self.last_latency_ms = output['planning_latency_ms']
        return output


def _create_runtime(method, config, checkpoint, jtp_config, jtp_enabled):
    if method.startswith('trace_'):
        from highway_env.planner.diffusion.config.experiment import load_mode_yaml, runtime_settings
        from highway_env.planner.diffusion.inference.runtime import DiffusionPlannerRuntime
        cfg = runtime_settings(load_mode_yaml(config))
        cfg.update(checkpoint=str(checkpoint), output_space='control', jtp_enabled=jtp_enabled,
                   jtp_config=str(jtp_config), jtp_control_execution_enabled=jtp_enabled,
                   diffusion_execution_enabled=False, diffusion_spline_enabled=False)
        return DiffusionPlannerRuntime(cfg)
    from highway_env.planner.transfuser_ar.runtime import TransFuserARRuntime
    return TransFuserARRuntime(checkpoint, device='auto')


def _metadata(runtime, method, checkpoint):
    if method.startswith('trace_'):
        m = runtime.model
        anchor = m.anchor_manager
        anchor_info = dict(runtime_kind=anchor.runtime_kind)
        if anchor.runtime_kind == 'a1':
            anchor_info['road_geometry_config'] = anchor.road_geometry_config
        model = SimpleNamespace(
            vehicle_model=SimpleNamespace(kind=m.vehicle_model.kind,
                koopman=SimpleNamespace(fuel_enabled=m.vehicle_model.koopman.fuel_enabled)),
            ctrl_cfg=SimpleNamespace(horizon_steps=m.ctrl_cfg.horizon_steps, dt=m.ctrl_cfg.dt),
            anchor_manager=SimpleNamespace(**anchor_info))
        return dict(model=model, output_space='control')
    return dict(model=SimpleNamespace(ar_config=runtime.model.ar_config),
                output_space='trajectory', checkpoint=str(checkpoint))


def _serve(connection, method, config, checkpoint, jtp_config, jtp_enabled):
    try:
        import torch
        runtime = _create_runtime(method, config, checkpoint, jtp_config, jtp_enabled)
        connection.send((True, _metadata(runtime, method, checkpoint)))
        while True:
            operation, value = connection.recv()
            if operation == 'stop':
                break
            if operation == 'reset':
                runtime.last_latency_ms = None
                if method.startswith('trace_'):
                    delegate = runtime._control_delegate
                    delegate.reset()
                    delegate.last_latency_ms = delegate.last_diffusion_latency_ms = None
                    delegate.last_jtp_latency_ms = 0.0
                    anchor = runtime.model.anchor_manager
                    for name in vars(anchor):
                        if name.startswith('last_'):
                            setattr(anchor, name, None)
                connection.send((True, None))
                continue
            features, kwargs = value
            if runtime.device.type == 'cuda':
                torch.cuda.synchronize(runtime.device)
            start = time.perf_counter()
            output = runtime.infer(features, **kwargs)
            output = {key: item.detach().cpu().numpy() if torch.is_tensor(item) else item
                      for key, item in output.items()}
            if runtime.device.type == 'cuda':
                torch.cuda.synchronize(runtime.device)
            output['planning_latency_ms'] = (time.perf_counter() - start) * 1000
            connection.send((True, output))
    except Exception:
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


@contextmanager
def inference_group(method, config, checkpoint, jtp_config, jtp_enabled):
    ctx = mp.get_context('spawn')
    connection, server = ctx.Pipe()
    process = ctx.Process(target=_serve, args=(server, method, config, checkpoint, jtp_config, jtp_enabled))
    process.start()
    server.close()
    try:
        if connection not in wait([connection, process.sentinel]):
            raise RuntimeError('Inference process exited during initialization')
        metadata = receive(connection)
        print(f"[INFERENCE READY] {method}: model loaded once for this payload group", flush=True)
        yield connection, metadata
    except BaseException:
        if process.is_alive():
            process.terminate()
        raise
    else:
        connection.send(('stop', None))
    finally:
        connection.close()
        process.join()
        process.close()


def run_episode(ctx, kwargs, connection=None, metadata=None):
    from .runner import _episode_worker
    if connection is not None:
        connection.send(('reset', None))
        receive(connection)
    process = ctx.Process(target=_episode_worker, kwargs={
        **kwargs, 'runtime_connection': connection, 'runtime_metadata': metadata,
    })
    process.start()
    try:
        process.join()
        if process.exitcode:
            raise RuntimeError(f"Episode process failed with exit code {process.exitcode}")
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()
