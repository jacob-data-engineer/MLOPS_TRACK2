"""Production-only, authenticated control of the dev web frontend."""
import http.client
import json
import os
import socket
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from ..auth import require_session

router = APIRouter()


class Action(BaseModel):
    action: Literal["start", "stop"]


def request_control(action=None):
    if os.environ.get("APP_ROLE") != "stable":
        raise HTTPException(403, "Use production to control the dev webpage")
    connection = http.client.HTTPConnection("localhost", timeout=50)
    try:
        connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.sock.settimeout(50)
        connection.sock.connect("/settings/dev-web-control.sock")
        connection.request("POST" if action else "GET", "/" + (action or "status"))
        response = connection.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise HTTPException(503, result.get("detail", "Dev webpage control unavailable"))
        return result
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise HTTPException(503, "Dev webpage control unavailable; no action confirmed") from exc
    finally:
        connection.close()


@router.get("/dev-web")
def dev_status(session=Depends(require_session)):
    return request_control()


@router.post("/dev-web")
def dev_action(payload: Action, session=Depends(require_session)):
    return request_control(payload.action)
