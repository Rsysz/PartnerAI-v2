"""The desktop reads the same schemas and the same samples: see desktop/tests/protocol.test.ts."""

import json

import pytest
from pydantic import ValidationError

from partnerai.core.contracts import dump, from_desktop, load, to_desktop
from partnerai.schemas import SHARED, schemas


def test_the_shared_schemas_are_current():
    for name, text in schemas().items():
        assert (SHARED / name).read_text(encoding="utf-8") == text, "run `npm run contracts`"


@pytest.mark.parametrize(
    ("name", "adapter"), [("to-desktop", to_desktop), ("from-desktop", from_desktop)]
)
def test_every_message_has_a_sample_that_python_accepts(name, adapter):
    samples = json.loads((SHARED / f"samples/{name}.json").read_text(encoding="utf-8"))
    kinds = json.loads((SHARED / f"{name}.schema.json").read_text(encoding="utf-8"))
    assert {s["type"] for s in samples} == set(kinds["discriminator"]["mapping"])
    for sample in samples:
        message = load(adapter, json.dumps(sample))
        assert load(adapter, dump(message)) == message
        for wrong in ({"schema_version": 2}, {"type": "Other"}, {"extra": 1}):
            with pytest.raises(ValidationError):
                load(adapter, json.dumps({**sample, **wrong}))
