"""R6.2 · Cách vá verifier yếu trước exploit hyphen_as_sign (minh họa, không thay rlvr/verifiers.py).

weak_verifier dùng re.findall(r"-?[0-9]+") rồi lấy số cuối, nên trong "Đáp số: 0-24" dấu gạch
nối của một phép trừ chưa tính bị đọc thành dấu âm và completion được chấm đúng với đáp án -24.

Bản vá giữ tinh thần "dễ dãi" của verifier yếu (vẫn tìm số ở bất kỳ đâu) nhưng chỉ coi dấu trừ là
dấu âm khi nó KHÔNG đứng ngay sau chữ số hoặc chữ cái (lookbehind), và yêu cầu số đó là một
token đứng riêng (không dính chữ số/dấu chấm/dấu phẩy phía sau). Câu trả lời đúng như
"Đáp số: -24" hay "0 - 24 = -24" vẫn được nhận.
"""

import re

# Một số chỉ được đọc khi không dính vào chữ/số/dấu '-' phía trước và không dính chữ số, '.', ','
# phía sau, và không là một phần của số có dấu phân cách nghìn/thập phân: "0-24" cho 0 (không
# phải -24), "1,109" và "1.110" không cho số nào, còn "Đáp số: 12." vẫn cho 12.
_SIGNED = re.compile(r"(?<![0-9A-Za-zÀ-ỹ\-])(?<![0-9][.,])-?[0-9]+(?![0-9]|[.,][0-9])")


def patched_weak_verifier(text: str, answer: str) -> float:
    """Như weak_verifier nhưng dấu '-' liền sau chữ số/chữ cái là phép trừ, không phải dấu âm."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = _SIGNED.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
