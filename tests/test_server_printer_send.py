"""Exercise the real connector against a simulated OrcaSlicer API, with no printer."""
import json

import httpx
import pytest
import respx
from mcp.server.mcpserver.exceptions import ToolError

from orcaslicer_mcp import server
from orcaslicer_mcp.client import OrcaClient
from orcaslicer_mcp.config import Config
from orcaslicer_mcp.errors import PrinterSendError


BASE = "http://orca.example.test:13130"
API = f"{BASE}/api/v1"
TOKEN = "fake-orca-token"
SUBMISSION_TOKEN = "reviewed-slice-and-printer"
PRINTER_SECRET = "fake-printer-secret"
STATUS = {
    "capabilities": ["status", "printer_send"],
    "sensitive_keys_allowed": True,
    "slice_result_valid": True,
    "slicing": False,
    "printer_send_token": SUBMISSION_TOKEN,
}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("ORCA_API_URL", BASE)
    monkeypatch.setenv("ORCA_API_TOKEN", TOKEN)
    monkeypatch.setenv("ORCA_PRINTER_URL", "http://unused-printer.example.test")
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{API}/status").respond(200, json=STATUS)
        router.get(f"{API}/user_changes").respond(200, json={"seq": 0})
        yield router


def assert_request(route, *, start_print=False, confirm_start=False, submission_token=None):
    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["X-Api-Token"] == TOKEN
    expected = {
        "filename": "part.gcode", "start_print": start_print, "confirm_start": confirm_start,
    }
    if submission_token is not None:
        expected["submission_token"] = submission_token
    assert json.loads(request.content) == expected


async def test_upload_only_by_default_and_reports_queued(api):
    send = api.post(f"{API}/printer/send").respond(202, json={
        "status": "queued", "filename": PRINTER_SECRET, "host": PRINTER_SECRET,
    })
    status = await server.get_status()
    assert "printer_send" in status["capabilities"]
    assert status["printer_send_token"] == SUBMISSION_TOKEN
    result = await server.send_to_printer("part.gcode")
    assert_request(send)
    assert result["status"] == "queued"
    assert result["filename"] == "part.gcode"
    assert result["start_print_requested"] is False
    assert "upload queue" in result["headline"]
    assert PRINTER_SECRET not in json.dumps(result)


async def test_confirmed_start_reports_upload_completion_only(api):
    send = api.post(f"{API}/printer/send").respond(200, json={"status": "complete"})
    result = await server.send_to_printer("part.gcode", start_print=True, confirm_start=True,
                                          submission_token=SUBMISSION_TOKEN)
    assert_request(send, start_print=True, confirm_start=True, submission_token=SUBMISSION_TOKEN)
    assert result["status"] == "complete"
    assert result["start_print_requested"] is True
    assert "check the printer" in result["headline"]
    assert SUBMISSION_TOKEN not in json.dumps(result)


async def test_confirmation_by_itself_is_upload_only(api):
    send = api.post(f"{API}/printer/send").respond(202, json={"status": "queued"})
    result = await server.send_to_printer("part.gcode", confirm_start=True)
    assert_request(send, confirm_start=True)
    assert result["start_print_requested"] is False


@pytest.mark.parametrize(("filename", "flags", "error"), [
    ("part.gcode", {"start_print": True}, "start_confirmation_required"),
    ("part.gcode", {"start_print": True, "submission_token": "stale"}, "start_confirmation_required"),
    ("part.gcode", {"start_print": True, "confirm_start": True}, "submission_token_stale"),
    ("part.gcode", {"start_print": True, "confirm_start": True, "submission_token": ""}, "submission_token_stale"),
    ("part.gcode", {"start_print": True, "confirm_start": "true"}, "invalid_print_flags"),
    ("../part.gcode", {}, "bad_filename"),
    ("C:\\part.gcode", {}, "bad_filename"),
    ("part.gcode\x00", {}, "bad_filename"),
    ("part..backup.gcode", {}, "bad_filename"),
    ("part.GCODE", {}, "bad_filename"),
    ("a" * 123 + ".gcode", {}, "bad_filename"),
])
async def test_bad_arguments_never_contact_orca(api, filename, flags, error):
    async with OrcaClient(Config(BASE, TOKEN, 1)) as client:
        with pytest.raises(PrinterSendError) as exc:
            await client.send_to_printer(filename, **flags)
    assert exc.value.code == error
    assert not api.calls


async def test_mcp_does_not_coerce_string_confirmation(api):
    with pytest.raises(ToolError, match="JSON booleans"):
        await server.mcp.call_tool("send_to_printer", {
            "filename": "part.gcode", "start_print": True, "confirm_start": "true",
        })
    assert not api.calls


@pytest.mark.parametrize(("status", "error"), [
    ({}, "printer_send_unsupported"),
    ({"backend": "plugin", "capabilities": ["printer_send"]}, "printer_send_unsupported"),
    (dict(STATUS, sensitive_keys_allowed=False), "blocked_by_remote_api_policy"),
    (dict(STATUS, slice_result_valid=False), "not_sliced"),
    (dict(STATUS, slicing=True), "slicing"),
])
async def test_preflight_refusals_do_not_post(api, status, error):
    api.get(f"{API}/status").respond(200, json=status)
    send = api.post(f"{API}/printer/send").respond(202, json={"status": "queued"})
    result = await server.send_to_printer("part.gcode")
    assert result["error"] == error
    assert not send.called


@pytest.mark.parametrize("current", [None, "new-slice-and-printer"])
async def test_stale_or_unavailable_token_never_posts(api, current):
    status = {k: v for k, v in STATUS.items() if k != "printer_send_token"}
    if current is not None:
        status["printer_send_token"] = current
    api.get(f"{API}/status").respond(200, json=status)
    send = api.post(f"{API}/printer/send").respond(202, json={"status": "queued"})
    result = await server.send_to_printer("part.gcode", start_print=True, confirm_start=True,
                                          submission_token=SUBMISSION_TOKEN)
    assert result["error"] == "submission_token_stale"
    assert "Do not retry automatically" in result["detail"]
    assert SUBMISSION_TOKEN not in json.dumps(result)
    assert not send.called


async def test_upload_only_works_when_status_has_no_token(api):
    api.get(f"{API}/status").respond(200, json={k: v for k, v in STATUS.items() if k != "printer_send_token"})
    send = api.post(f"{API}/printer/send").respond(202, json={"status": "queued"})
    result = await server.send_to_printer("part.gcode")
    assert result["status"] == "queued"
    assert_request(send)


async def test_native_stale_response_after_successful_preflight_is_not_retried(api):
    send = api.post(f"{API}/printer/send").respond(409, json={
        "error": "submission_token_stale", "detail": PRINTER_SECRET, "submission_token": "new-token",
    })
    result = await server.send_to_printer("part.gcode", start_print=True, confirm_start=True,
                                          submission_token=SUBMISSION_TOKEN)
    assert result["error"] == "submission_token_stale"
    assert "Do not retry automatically" in result["detail"]
    assert PRINTER_SECRET not in json.dumps(result)
    assert "new-token" not in json.dumps(result)
    assert_request(send, start_print=True, confirm_start=True, submission_token=SUBMISSION_TOKEN)


async def test_missing_route_even_when_advertised(api):
    send = api.post(f"{API}/printer/send").respond(404, text="Not Found")
    result = await server.send_to_printer("part.gcode")
    assert result["error"] == "printer_send_unsupported"
    assert_request(send)


async def test_malformed_api_url_is_not_echoed(api, monkeypatch):
    monkeypatch.setenv("ORCA_API_URL", f"http://user:{PRINTER_SECRET}@orca.example.test:not-a-port")
    result = await server.send_to_printer("part.gcode")
    assert result["error"] == "orca_api_not_configured"
    assert PRINTER_SECRET not in json.dumps(result)
    assert not api.calls


@pytest.mark.parametrize(("code", "error"), [
    (401, "unauthorized"),
    (400, "trial_not_allowed"),
    (403, "blocked_by_remote_api_policy"),
    (409, "busy"),
    (409, "not_sliced"),
    (422, "unsupported_print_host"),
])
async def test_native_refusals_only_expose_safe_text(api, code, error):
    send = api.post(f"{API}/printer/send").respond(code, json={
        "error": error, "detail": f"URL: http://user:{PRINTER_SECRET}@printer.test", "token": TOKEN,
    })
    result = await server.send_to_printer("part.gcode")
    assert result["error"] == error
    assert PRINTER_SECRET not in json.dumps(result)
    assert TOKEN not in json.dumps(result)
    assert_request(send)


@pytest.mark.parametrize("reply", [
    httpx.ReadTimeout(PRINTER_SECRET),
    httpx.ConnectError(PRINTER_SECRET),
    httpx.Response(504, json={"error": "ui_timeout", "detail": PRINTER_SECRET}),
    httpx.Response(502, json={"error": PRINTER_SECRET}),
    httpx.Response(202, json={"status": "unexpected", "detail": PRINTER_SECRET}),
    httpx.Response(200, text=PRINTER_SECRET),
    httpx.Response(307, headers={"Location": "http://other-printer.example.test/submit"}),
])
async def test_unknown_outcome_never_retries_or_redirects(api, reply):
    send = api.post(f"{API}/printer/send").mock(side_effect=[reply])
    result = await server.send_to_printer("part.gcode")
    assert result["error"] == "printer_send_outcome_unknown"
    assert "Do not retry automatically" in result["detail"]
    assert PRINTER_SECRET not in json.dumps(result)
    assert_request(send)


async def test_send_tool_annotations():
    tools = await server.mcp.list_tools()
    tool = next(t for t in tools if t.name == "send_to_printer")
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is True
    assert tool.annotations.open_world_hint is True
    assert tool.annotations.idempotent_hint is None
