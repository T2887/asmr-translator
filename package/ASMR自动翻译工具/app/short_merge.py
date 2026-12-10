# -*- coding: utf-8 -*-
"""碎片行合并后处理（纯函数，无第三方依赖）。

用途：把「≤1 字」的碎片字幕行（日语台词被切碎后只剩「是 / 不 / 嗯」之类）
尽量并入相邻的正常行，压低碎片数量；同时**不破坏词级时间轴**（只把两条
时间区间并成一条，不改内部词边界）、**不跨越长静音合并**（gap 上限）、
**不把跨句号的一整句吃掉**（合并后字数上限，且只动碎片行）。

对外接口：

    merge_short_rows(rows, *, max_zh=1, max_gap=0.6, max_join_sec=8.0,
                     max_chars=24, keep_edge=False) -> (new_rows, stats)

约束与语义见函数 docstring。整份逻辑是纯函数：不读环境变量、不写文件，
输入不改（内部先拷贝）。
"""


def _zh(row):
    """取一行的文本（键名 zh），容错成 str。"""
    v = row.get("zh", "")
    if v is None:
        return ""
    return v if isinstance(v, str) else str(v)


def merge_short_rows(rows, *, max_zh=1, max_gap=0.6, max_join_sec=8.0,
                     max_chars=24, keep_edge=False):
    """合并碎片行。

    参数
    ----
    rows : list[dict]
        至少含 ``start``(float 秒)、``end``(float 秒)、``zh``(str) 的字典列表。
        可含其它键；合并后保留被保留行的其它字段（新行取被保留行的字段）。
    max_zh : int
        判定「碎片」的阈值：``len(zh.strip()) <= max_zh`` 即碎片。
    max_gap : float
        与前/后行的间隔上限：``gap = row.start - prev.end <= max_gap`` 才合。
    max_join_sec : float
        合并后跨度上限：``min(start) -> max(end) <= max_join_sec``。
    max_chars : int
        合并后文本长度上限（按字符数）：``len(left.zh + right.zh) <= max_chars``。
    keep_edge : bool
        为 True 时，首行 / 尾行的碎片不合并。

    合并策略
    --------
    · 判定为碎片的行，优先并入**前一行**（前一行作为被保留行：新行 start 取
      前.start，end 取后.end，其它字段取前一行）。
    · 没有前一行（首行碎片）时并入**后一行**（后一行作为被保留行）。
    · 后一行合并后成为新行的一部分，不再单独处理。
    · 结果整体保持**单调不重叠**：若某行 end 超过下一行 start，裁剪
      ``end = min(end, 下一行.start)``。

    返回
    ----
    (new_rows, stats)
    stats = {"merged": 合并发生次数, "before": 原行数, "after": 新行数,
             "short_before": 原碎片数, "short_after": 新碎片数}
    """
    items = [dict(r) for r in rows]
    n = len(items)
    before = n
    short_before = sum(1 for r in items if len(_zh(r).strip()) <= max_zh)

    def _short(r):
        return len(_zh(r).strip()) <= max_zh

    def _can(left, right):
        # gap：右.start - 左.end（允许负值=重叠）
        gap = float(right["start"]) - float(left["end"])
        if gap > max_gap:
            return False
        # 合并后跨度 = min(start) -> max(end)
        span = (max(float(left["end"]), float(right["end"]))
                - min(float(left["start"]), float(right["start"])))
        if span > max_join_sec + 1e-9:
            return False
        # 合并后文本长度
        if len(_zh(left) + _zh(right)) > max_chars:
            return False
        return True

    out = []
    merged = 0
    locked = set()          # keep_edge 下被保护、不得再被并入的边界碎片行 id
    i = 0
    while i < n:
        cur = items[i]
        edge = (i == 0 or i == n - 1)

        # 非碎片，或 keep_edge 的边界碎片 —— 原样保留
        if (not _short(cur)) or (keep_edge and edge):
            c = dict(cur)
            out.append(c)
            if keep_edge and edge and _short(cur):
                locked.add(id(c))
            i += 1
            continue

        # 碎片：优先并入前一行
        if out:
            prev = out[-1]
            if id(prev) not in locked and _can(prev, cur):
                prev["end"] = cur["end"]
                prev["zh"] = _zh(prev) + _zh(cur)
                if float(prev["end"]) < float(prev["start"]):
                    prev["end"] = prev["start"]
                merged += 1
                i += 1
                continue
            out.append(dict(cur))
            i += 1
            continue

        # 首行碎片（没有前一行）—— 并入后一行
        if i + 1 < n and _can(cur, items[i + 1]):
            nxt = items[i + 1]
            newrow = dict(nxt)           # 被保留行 = 后一行
            newrow["start"] = cur["start"]
            newrow["end"] = nxt["end"]
            newrow["zh"] = _zh(cur) + _zh(nxt)
            out.append(newrow)
            merged += 1
            i += 2
            continue

        out.append(dict(cur))
        i += 1

    # 单调不重叠：裁剪 end = min(end, 下一行.start)
    for k in range(len(out) - 1):
        e = float(out[k]["end"])
        ns = float(out[k + 1]["start"])
        if e > ns:
            ne = ns
            if ne < float(out[k]["start"]):
                ne = float(out[k]["start"])
            out[k]["end"] = ne

    short_after = sum(1 for r in out if len(_zh(r).strip()) <= max_zh)
    stats = {
        "merged": merged,
        "before": before,
        "after": len(out),
        "short_before": short_before,
        "short_after": short_after,
    }
    return out, stats
