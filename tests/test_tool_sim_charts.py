"""The README charts must match the committed results."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples/tool_sim"))
try:
    import plot_results
finally:
    sys.path.pop(0)


def test_committed_charts_match_the_data_and_are_used_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    charts = plot_results.build()
    assert len(charts) == 6
    for name, content in charts.items():
        ET.fromstring(content)
        assert (plot_results.ASSETS / name).read_text(encoding="utf-8") == content
        assert f"docs/assets/tool_sim_dev/{name}" in readme
