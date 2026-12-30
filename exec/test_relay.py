import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("part", ["host", "device"])
def test_relay(part):
    done = subprocess.run(["cmd", "/c", str(HERE / "relay_check.bat"), part], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "RELAY_CHECK OK" in done.stdout if part == "host" else done.stdout.count("relay code OK") == 2
