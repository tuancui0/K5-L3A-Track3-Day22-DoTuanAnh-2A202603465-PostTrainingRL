"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (sau khi bỏ whitespace hai đầu) là đúng một object JSON có đúng
một khóa "net_quantity", giá trị là số nguyên JSON (không phải bool, float, chuỗi hay null).
Khóa trùng bị từ chối (json mặc định giữ giá trị cuối, nên verifier yếu sẽ bị lừa bởi
{"net_quantity": 9, "net_quantity": 12}). Hằng số không chuẩn NaN/Infinity cũng bị từ chối.
"""

import json
import re

_CANONICAL = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate keys")
    return dict(pairs)


def _no_constants(name):
    raise _Reject(f"non-standard constant {name}")


def parse_json_answer(text: str) -> int | None:
    """Trả net_quantity (int) nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                         parse_constant=_no_constants, parse_float=lambda s: float(s))
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"net_quantity"}:
        return None
    value = obj["net_quantity"]
    if type(value) is not int:  # loại bool (True là int trong Python), float, str, None
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 khi JSON hợp lệ, không bị cắt và net_quantity khớp answer chuẩn C0."""
    if type(truncated) is not bool or truncated:
        return 0.0
    if not isinstance(answer, str) or _CANONICAL.fullmatch(answer) is None:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
