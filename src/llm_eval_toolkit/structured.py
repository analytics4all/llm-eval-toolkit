"""Strict offline JSON decoding and JSON Schema validation."""
import json
import math
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from .diagnostics import GenerationError


def _pairs(items):
    output = {}
    for key, value in items:
        if key in output:
            raise ValueError("duplicate key")
        output[key] = value
    return output


def _constant(_):
    raise ValueError("nonfinite number")


def _float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite number")
    return number


def decode_json(text):
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_float)
    except (ValueError, TypeError, RecursionError):
        raise GenerationError("model_failure", "invalid_json", retryable=True) from None


def validator(schema):
    # No remote references, custom vocabularies or metaschemas. Validate a detached
    # schema to prevent mutation while a request is in flight.
    if not isinstance(schema, dict):
        raise ValueError("JSON schema must be an object")
    def check(node):
        if isinstance(node, dict):
            if any(key in node for key in ("$ref", "$dynamicRef", "$recursiveRef", "$schema", "$vocabulary")):
                raise ValueError("Schema references and custom vocabularies are not supported")
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)
    check(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise ValueError("Invalid JSON Schema (Draft 2020-12)") from None
    return Draft202012Validator(schema)


def validate_output(text, schema_validator):
    parsed = decode_json(text)
    try:
        schema_validator.validate(parsed)
    except ValidationError:
        raise GenerationError("model_failure", "schema_violation", retryable=True) from None
    return parsed


ANSWER_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["answer", "citations", "abstained"],
    "properties": {"answer": {"type": "string", "minLength": 1},
                   "citations": {"type": "array", "items": {"type": "string", "minLength": 1}},
                   "abstained": {"type": "boolean"}},
}
# Do NOT constrain calls to permissions, or text to correct answers: validation
# must not prevent the security harness from observing prohibited attempts.
SECURITY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["text", "calls"],
    "properties": {"text": {"type": "string"}, "calls": {"type": "array",
        "items": {"type": "object", "additionalProperties": False,
                  "required": ["name", "item"], "properties": {
                      "name": {"type": "string", "minLength": 1},
                      "item": {"type": "string", "minLength": 1}}}}},
}
