"""Render a new Azure Automation runbook and receipt; do not contact Azure."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy


def render(settings_path, output):
    source_path = Path(__file__).with_name("horizondb-scale-guard.py")
    guard = runpy.run_path(str(source_path))
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    _, enrolled = guard["validate_p2_wave"](settings)
    digest = guard["settings_sha256"](settings)
    runbook = f"EnforceP2-{settings['waveId']}"
    if any(lane["source"] != "csv" for lane, _ in enrolled):
        runbook += f"-{digest[:16]}"
    invocation = f"\nmain_p2_wave(json.loads({json.dumps(settings, allow_nan=False)!r}))\n"
    source = (source_path.read_text(encoding="utf-8") + invocation).encode()
    compile(source, str(output), "exec")
    with output.open("xb") as file:
        file.write(source)
    return {
        "runbook": runbook,
        "guardConfigSha256": digest,
        "sourceSha256": hashlib.sha256(source).hexdigest(),
        "enrolledDeletionScopes": [scope for _, scope in enrolled],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.settings, args.output)))
