import importlib.util
from pathlib import Path
import socketserver
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from ppe_pipeline_api.routers import environment


def test_control_denied_on_dev(monkeypatch):
    monkeypatch.setenv("APP_ROLE", "dev")
    with pytest.raises(HTTPException) as exc:
        environment.request_control("stop")
    assert exc.value.status_code == 403


def test_requires_login_and_validates_action(monkeypatch):
    app = FastAPI()
    app.include_router(environment.router)
    client = TestClient(app)
    assert client.get("/dev-web").status_code == 401
    assert client.post("/dev-web", json={"action": "stop"}).status_code == 401
    app.dependency_overrides[environment.require_session] = lambda: {}
    control = Mock(return_value={"running": False, "state": "exited"})
    monkeypatch.setattr(environment, "request_control", control)
    assert client.post("/dev-web", json={"action": "restart-worker"}).status_code == 422
    control.assert_not_called()
    assert client.post("/dev-web", json={"action": "stop"}).status_code == 200
    control.assert_called_once_with("stop")


def test_host_broker_only_targets_dev_web(monkeypatch):
    # Windows test runners lack UnixStreamServer; no listener is opened here.
    monkeypatch.setattr(socketserver, "UnixStreamServer", socketserver.TCPServer, raising=False)
    spec = importlib.util.spec_from_file_location("broker", Path(__file__).parents[1] / "scripts/dev_web_control.py")
    broker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(broker)
    run = Mock(return_value=Mock(stdout="running"))
    monkeypatch.setattr(broker.subprocess, "run", run)
    broker.perform("stop")
    assert run.call_args_list[1].args[0] == ["/usr/bin/docker", "stop", "--time", "30", "track2-app-dev"]
    assert all("track2-app-dev-worker" not in call.args[0] for call in run.call_args_list)
    with pytest.raises(ValueError):
        broker.perform("stop; docker stop production")
    run.reset_mock()
    broker.perform("start")  # already running: no mutation
    assert all(call.args[0][1] == "inspect" for call in run.call_args_list)
