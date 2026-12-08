"""S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu và cộng sự, 2025).

Hai thay đổi so với GRPO trong rlvr/objectives.py:
  1. Advantage chỉ trừ trung bình nhóm, KHÔNG chia std (tương đương scale="none"), để bài quá dễ
     hoặc quá khó (std nhỏ) không bị phóng đại trọng số.
  2. Loss gộp bằng tổng token giữ lại chia cho một hằng số (số completion x max_completion_length),
     không chia cho độ dài từng completion, nên không còn thiên vị độ dài.

Ví dụ tính tay (xem test_dr_grpo.py):
  rewards [1, 0, 0, 1], G=4: mean 0.5 -> advantage [0.5, -0.5, -0.5, 0.5]
  (GRPO chia std mẫu 0.577 + 1e-4 cho ±0.8659).
  per_token [[-1], [1, 1, 1, 5]], mask [[1], [1, 1, 1, 0]], max_len 4:
  tổng giữ lại = -1 + 3 = 2; mẫu số = 2 completion x 4 = 8 -> loss 0.25
  (GRPO 0.0, DAPO 0.5).
"""

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    aggregate_loss(per_token, mask, "dapo")  # tái dùng phần kiểm hình dạng/kiểu
    if not per_token:
        return 0.0
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len.")
    total = sum(x for row, flags in zip(per_token, mask) for x, m in zip(row, flags) if m == 1)
    return total / (len(per_token) * max_len)
