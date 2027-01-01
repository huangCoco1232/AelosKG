
from __future__ import annotations
from typing import Dict, Any, List, Tuple
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
import json
import os

E_REQUIRED = "E_REQUIRED"
E_RANGE = "E_RANGE"
E_ENUM = "E_ENUM"
E_TYPE = "E_TYPE"

class SHACLValidator:
    def __init__(self, schema_path: str):
        with open(schema_path, 'r', encoding='utf-8') as f:
            self.schema = json.load(f)
        self.validator = Draft202012Validator(self.schema)

    def validate(self, data: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
        errors: List[Dict[str, Any]] = []
        for err in sorted(self.validator.iter_errors(data), key=lambda e: e.path):
            code = self._map_code(err)
            pointer = "/" + "/".join([str(p) for p in err.absolute_path])
            errors.append({
                "code": code,
                "message": err.message,
                "pointer": pointer or "/"
            })
        return (len(errors) == 0, errors)

    def _map_code(self, err: ValidationError) -> str:
        if err.validator == "required":
            return E_REQUIRED
        if err.validator in ("minimum","maximum","exclusiveMinimum","exclusiveMaximum"):
            return E_RANGE
        if err.validator == "enum":
            return E_ENUM
        if err.validator in ("type","format","pattern","additionalProperties"):
            return E_TYPE
        # default
        return "E_OTHER"
