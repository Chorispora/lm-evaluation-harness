import pytest


pytest.importorskip("jsonschema")
from lm_eval.tasks.jsonschema_bench import metrics


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("null", True),
        ("  {}  ", True),
        ("```json\n{}\n```", True),
        ("```\nnull\n```", True),
        ("n{}", False),
        ("{}son", False),
        ("```json\n{}", False),
    ],
)
def test_json_metrics_only_strip_paired_fences(prediction, expected):
    references = ["{}"]
    assert metrics.json_validity(references, [prediction]) is expected
    assert metrics.schema_compliance(references, [prediction]) is expected
