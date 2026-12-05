import os
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from jagx.local_tools_api import router, _PENDING


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("JAGX_ENABLE_LOCAL_TOOLS", "1")
    app = FastAPI()
    app.include_router(router)
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))


def test_catalog_is_loopback_only(client):
    response = client.get("/v1/local-tools/catalog")
    assert response.status_code == 200
    assert "project.create" in response.json()["actions"]


def test_disabled_by_default(client, monkeypatch):
    monkeypatch.delenv("JAGX_ENABLE_LOCAL_TOOLS")
    assert client.get("/v1/local-tools/catalog").status_code == 404


def test_proposal_requires_confirmation_and_executes_once(client, monkeypatch):
    calls = []
    monkeypatch.setattr("jagx.local_tools_api.tool_registry.execute",
                        lambda action, args, approved=False: calls.append((action, args, approved)) or
                        {"status": "completed", "action": action})
    proposed = client.post("/v1/local-tools/proposals", json={
        "action": "project.create",
        "arguments": {"root": "/tmp/jagx-tests", "name": "demo", "template": "web"},
    })
    assert proposed.status_code == 200
    data = proposed.json()
    assert data["requires_user_approval"] is True
    assert calls == []
    executed = client.post("/v1/local-tools/execute", json={"approval_token": data["approval_token"]})
    assert executed.status_code == 200
    assert calls[0][0] == "project.create" and calls[0][2] is True
    assert client.post("/v1/local-tools/execute", json={"approval_token": data["approval_token"]}).status_code == 410


def test_execute_cannot_change_proposed_arguments(client, monkeypatch):
    calls = []
    monkeypatch.setattr("jagx.local_tools_api.tool_registry.execute",
                        lambda action, args, approved=False: calls.append((action, args)) or {"status": "completed"})
    proposal = client.post("/v1/local-tools/proposals", json={
        "action": "workspace.read", "arguments": {"root": ".", "path": "README.md"}
    }).json()
    client.post("/v1/local-tools/execute", json={"approval_token": proposal["approval_token"]})
    assert calls == [("workspace.read", {"root": ".", "path": "README.md"})]
