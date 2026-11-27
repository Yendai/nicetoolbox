import json
import urllib.request

from nicetoolbox.live.cue_matrix import CueMatrix, load_cue_config
from nicetoolbox.live.cues import CueEvent
from nicetoolbox.live.ui import UiServer


def _event(behaviour="body_crossing", part="arms", state="start"):
    return CueEvent(behaviour, 0, part, state, 3.0, 90, 1.0)


def _read_sse_message(stream) -> dict:
    data = None
    while True:
        line = stream.readline().decode().rstrip("\n")
        if line.startswith("data: "):
            data = line[len("data: ") :]
        elif line == "" and data is not None:
            return json.loads(data)


def test_server_serves_the_page_and_pushes_cues():
    matrix = CueMatrix(load_cue_config())
    ui = UiServer(port=0, grid=matrix.describe)
    try:
        assert ui.url.startswith("http://127.0.0.1:")
        page = urllib.request.urlopen(ui.url, timeout=5).read().decode()
        assert "navigator.bluetooth" in page

        stream = urllib.request.urlopen(ui.url + "events", timeout=5)
        hello = _read_sse_message(stream)
        assert hello["type"] == "hello"
        assert [c["label"] for c in hello["grid"]["cells"]][1] == "Arms crossed"

        event = _event()
        ui.publish_event(event, matrix.update(event), matrix.mask)
        message = _read_sse_message(stream)
        assert message["type"] == "cue"
        assert message["commands"] == ["P010000:200,150;010000:200,0", "M010000"]
        assert message["mask"] == "010000"
        assert message["part"] == "arms" and message["state"] == "start"

        ui.publish_commands(["P010000:200,150;010000:200,0"])
        assert _read_sse_message(stream) == {"type": "band", "commands": ["P010000:200,150;010000:200,0"]}
        stream.close()
    finally:
        ui.close()


def test_video_is_only_wanted_while_a_page_watches():
    ui = UiServer(port=0)
    try:
        assert not ui.wants_video
        ui.publish_frame(b"\xff\xd8fake-jpeg\xff\xd9")
        stream = urllib.request.urlopen(ui.url + "video.mjpg", timeout=5)
        assert stream.readline() == b"--frame\r\n"
        assert ui.wants_video
        stream.close()
    finally:
        ui.close()
