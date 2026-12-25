"""Until the API exists (S8), the written contract and configs/api.yaml must name the same things."""
import re

from c03.common import config
from c03.common.paths import COMPONENT_ROOT


def test_contract_lists_exactly_the_configured_routes_and_states():
    text = (COMPONENT_ROOT / "docs" / "API_CONTRACT.md").read_text(encoding="utf-8")
    api = config.load("api")
    assert set(re.findall(r"^\| (?:GET|POST) `([^`]+)`", text, re.M)) == set(api["routes"])
    for word in [*api["states"], api["rest_prefix"], api["websocket_path"], str(api["port"])]:
        assert word in text
