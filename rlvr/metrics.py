"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return type(value) is int


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID, ít nhất một ID.")
    if not all(_nonempty_str(task_id) for task_id in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_finite(a[i]) and _is_finite(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    delta = {i: a[i] - b[i] for i in ids}
    strata: dict[str, list[str]] = {}
    for task_id in sorted(ids):
        strata.setdefault(families[task_id], []).append(task_id)
    ordered = [(family, strata[family]) for family in sorted(strata)]
    total = len(ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for _, members in ordered:
            m = len(members)
            for _ in range(m):
                acc += delta[members[rng.randrange(m)]]
        means.append(acc / total)
    means.sort()
    # ceil(p * iters) - 1 với p = 25/1000 và 975/1000, tính bằng số nguyên để tránh lỗi làm tròn.
    lo_index = max(0, -(-25 * iters // 1000) - 1)
    hi_index = max(0, -(-975 * iters // 1000) - 1)
    point = sum(delta[i] for i in sorted(ids)) / total
    return point, means[lo_index], means[hi_index]


_BOOL_FIELDS = ("greedy", "formatted", "truncated")


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("checkpoint", "family", "id"):
        if not _nonempty_str(row.get(key)):
            raise ValueError(f"{key} phải là str khác rỗng.")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    for key in _BOOL_FIELDS:
        if type(row.get(key)) is not bool:
            raise ValueError(f"{key} phải là bool.")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def _block(rows: list[dict], k_list) -> dict:
    """Các số tổng hợp của một nhóm dòng (một checkpoint hoặc một họ)."""
    by_id: dict[str, list[dict]] = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    result = {}
    for k in k_list:
        values = []
        for task_id in sorted(by_id):
            sampled = [r for r in by_id[task_id] if not r["greedy"]]
            values.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
        result[f"pass_at_{k}"] = sum(values) / len(values)
    greedy = [r for r in rows if r["greedy"]]
    result["greedy_accuracy"] = sum(r["correct"] for r in greedy) / len(greedy)
    result["format_rate"] = sum(int(r["formatted"]) for r in rows) / len(rows)
    result["truncation_rate"] = sum(int(r["truncated"]) for r in rows) / len(rows)
    result["mean_length"] = sum(r["length"] for r in rows) / len(rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy int dương.")
    k_list = tuple(k_list)
    if not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương duy nhất.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        _validate_row(row)
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "idx": set(), "sampled": 0, "greedy": 0})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ trong {row['checkpoint']}.")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError(f"Trùng sample_idx cho {row['checkpoint']}/{row['id']}.")
        pair["idx"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "sampled"] += 1
    for (checkpoint, task_id), pair in pairs.items():
        if pair["greedy"] != 1 or pair["sampled"] < 1:
            raise ValueError(f"{checkpoint}/{task_id} cần đúng một greedy và ít nhất một mẫu thường.")
        if any(k > pair["sampled"] for k in k_list):
            raise ValueError(f"k lớn hơn số mẫu thường của {checkpoint}/{task_id}.")

    by_checkpoint: dict[str, list[dict]] = {}
    for row in rows:
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)
    summary = {}
    for checkpoint in sorted(by_checkpoint):
        subset = by_checkpoint[checkpoint]
        entry = _block(subset, k_list)
        by_family: dict[str, list[dict]] = {}
        for row in subset:
            by_family.setdefault(row["family"], []).append(row)
        entry["by_family"] = {family: _block(by_family[family], k_list) for family in sorted(by_family)}
        summary[checkpoint] = entry
    return summary
