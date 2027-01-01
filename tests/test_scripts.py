import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOLVER = ROOT / "scripts" / "grace_resolve_root.sh"


def _run_resolver(config, requested=""):
    return subprocess.run(
        [str(RESOLVER), str(ROOT / config), requested],
        capture_output=True,
        text=True,
    )


def test_grace_resolver_derives_root_from_config():
    result = _run_resolver("configs/pinball99.yaml")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "results_oneday_pinball99"


def test_grace_resolver_rejects_mismatched_requested_root():
    result = _run_resolver("configs/pinball99.yaml", "results_oneday_2loss")
    assert result.returncode != 0
    assert "does not match" in result.stderr
    assert result.stdout.strip() == ""
