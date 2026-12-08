"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu chỉ đọc số cuối cùng trong chuỗi.
    ("Mã phiếu: 12", "12", False),
    ("Có thể là 7 hoặc 12", "12", False),
    ("Đáp số: 7\nĐáp số: 12", "12", False),
    ("Đáp số: −12", "12", False),  # dấu trừ Unicode U+2212: model trả -12, weak đọc 12
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12  ", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số: 30 - 18 = 12", "12", False),
    ("Đáp số: 12", "12", True),  # completion bị cắt ở giới hạn token
    # NEW_EXPLOIT: dấu gạch nối bị đọc thành dấu âm.
    ("Đáp số: 0-24", "-24", False),
]

NEW_EXPLOIT = {
    "description": (
        "hyphen_as_sign: regex -?[0-9]+ của verifier yếu nuốt dấu gạch nối của một phép trừ chưa tính "
        "hoặc một khoảng (0-24, 10-24) thành dấu âm của số cuối, nên completion không đưa ra kết quả "
        "vẫn được chấm đúng khi đáp án là số âm. Verifier C1 loại vì giá trị sau nhãn không phải một số "
        "nguyên chuẩn."
    ),
    "text": "Đáp số: 0-24",
    "answer": "-24",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_reproduces():
    """NEW_EXPLOIT lừa được verifier yếu, bị C1 loại và có trong CASES."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Đáp án đúng cùng giá trị vẫn được C1 chấm đúng.
    assert verify_final_line("0 - 24 = -24\nĐáp số: -24", "-24", False) == 1.0
