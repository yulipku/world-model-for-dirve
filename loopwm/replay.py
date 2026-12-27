"""Generate a standalone, offline replay. No remote data requests."""
import json
from pathlib import Path


def export(demos, path):
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    payload = json.dumps(demos,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    Path(path).write_text(template.replace("__DEMOS__",payload),encoding="utf-8")
