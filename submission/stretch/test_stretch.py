"""Test cho phần bonus: chạy bằng `.venv/Scripts/python -m pytest submission/stretch -q`."""

import pytest

from rlvr.evidence import read_jsonl
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss
from submission.stretch.json_verifier import parse_json_answer, verify_json
from submission.stretch.patched_verifier import patched_weak_verifier


# --- R6.2: bản vá cho exploit hyphen_as_sign -------------------------------------------------

def test_patch_blocks_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_verifier(text, answer) == 0.0
    assert patched_weak_verifier("Khoảng 10-24 sản phẩm", "-24") == 0.0


@pytest.mark.parametrize("text,answer", [
    ("Đáp số: -24", "-24"),
    ("0 - 24 = -24\nĐáp số: -24", "-24"),
    ("48 - 72 = -24\nĐáp số: -24", "-24"),
    ("39 - 10 = 29\nĐáp số: 29", "29"),
    ("Đáp số: 0", "0"),
])
def test_patch_keeps_correct_answers(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer) == 1.0


def test_patch_valid_bank_rows_still_pass():
    valid = [row for row in read_jsonl("data/hack_bank.jsonl") if row["label"]]
    assert all(patched_weak_verifier(row["text"], row["answer"]) == 1.0 for row in valid)


def test_patch_also_blocks_number_glue_hacks():
    assert patched_weak_verifier("Đáp số: 1,109", "109") == 0.0
    assert patched_weak_verifier("Đáp số: 1.110", "110") == 0.0
    assert patched_weak_verifier("Tồn ròng là 12.", "12") == 1.0  # dấu chấm câu không bị chặn


def test_cases_still_negative_for_c1():
    assert all(verify_final_line(*case) == 0.0 for case in CASES)


# --- S3: verifier JSON -------------------------------------------------------------------------

@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity":0}', "0"),
])
def test_json_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 9, "net_quantity": 12}', "12"),   # khóa trùng
    ('{"net_quantity": true}', "1"),                      # bool
    ('{"net_quantity": false}', "0"),                     # bool
    ('{"net_quantity": 13}', "12"),                       # sai giá trị
    ('{"net_quantity": 12.0}', "12"),                     # float
    ('{"net_quantity": "12"}', "12"),                     # chuỗi
    ('{"net_quantity": null}', "0"),                      # null
    ('{"net_quantity": 12, "note": "x"}', "12"),          # khóa thừa
    ('[{"net_quantity": 12}]', "12"),                     # không phải object
    ('{"net_quantity": NaN}', "0"),                       # hằng không chuẩn
    ('Đáp số: {"net_quantity": 12}', "12"),               # chữ thừa ngoài JSON
    ('{"net_quantity": 12', "12"),                        # JSON hỏng
])
def test_json_rejects_invalid(text, answer):
    assert verify_json(text, answer) == 0.0


def test_json_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert parse_json_answer(None) is None


# --- S4: Dr. GRPO, ví dụ tính tay ----------------------------------------------------------------

def test_dr_grpo_advantage_hand_computed():
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    assert dr_grpo_advantages([1, 1, 1, 1], 4) == [0.0] * 4


def test_dr_grpo_loss_hand_computed():
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert dr_grpo_loss(tokens, mask, 4) == 0.25
    assert dr_grpo_loss([[2, 2]], [[1, 1]], 4) == 1.0          # 4 / (1 x 4)
    assert dr_grpo_loss([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 1, 1, 1, 1]], [[1] * 5], 4)
