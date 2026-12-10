# -*- coding: utf-8 -*-
"""台本强制对齐（代号 P1，路线B）：日文台本 .txt + 音频 → 带时间轴的字幕 .vtt

为什么要有这一层
────────────────
产品现有的 ASR 链路（light_asr / d_语音识别）是「先识别、再按 VAD 段切句」，
字幕文本来自 ASR 的识别结果。对「有台本」的音声作品这是浪费：
· ASR 再准也会错字、漏句、把专名识别错；
· 用户手里本来就有逐字台本，文本应当是**台本原文**，ASR 只用来提供时间。

路线B（本文件）不引入任何新模型、不碰许可红线：
  1. 用 Haas 对整段音频识别，拿到 text + 每个 token 的 (start, end)；
  2. 台本与识别文本都做归一化（全半角、去标点空格、数字统一），
     并保留「归一化字符 → 台本原字符」的映射；
  3. 两条归一化字符序列做 Levenshtein 编辑距离 DP 对齐
     （Hirschberg 分治，O(n·m) 时间、O(min(n,m)) 空间）；
     把识别文本每个 token 的时间区间摊到它覆盖的字符上，
     再把时间「搬」给台本对应字符；
  4. 台本里 ASR 漏识别（insertion）的字符用前后已知时间 + 能量 VAD 段边界
     做线性插值；
  5. 按台本的行/句边界聚合，产出每条字幕的 (start, end, 文本)；
  6. 写 .vtt（可选同时出 .srt）；--translate 时调用 light_translate 译成中文，
     任何一步失败都优雅降级为「不翻译 / 保留日文原文」。

对外接口
────────
    align(script_path, audio_path, out_path, translate=False, **opts) -> list[cue]
        cue = (start_sec, end_sec, text)
        opts: srt=False, max_line_chars=42, num_threads=None, hotwords=None,
              use_vad=True, glossary_stem=None, translate_port=None

    CLI:
        python align_script.py --script x.txt --audio x.wav --out x.vtt [--translate]

只 import asr_engine / light_translate（light_translate 只在 --translate 时惰性导入）；
本文件不改动任何现有链路，可独立运行、可被 pipeline 调用。
"""
import io
import os
import re
import sys
import unicodedata

# ── 常量 ──

# 句子级强断点：字幕按这些符号断句（保留在文本里，不参与归一化对齐）
_STRONG_PUNCT = set("。！？!?…‥♪♡♥")
# 弱断点（长行再切时优先在这些位置断）
_WEAK_PUNCT = set("、，,；;：: ・")

# Haas tokens 里偶发的字节回退 token，形如 <0xE3>
_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

# 汉字数字 → 阿拉伯数字（单字符映射，用于「数字统一」；十百千万保持原样）
_KANJI_NUM = {
    "〇": "0", "零": "0", "一": "1", "二": "2", "三": "3", "四": "4",
    "五": "5", "六": "6", "七": "7", "八": "8", "九": "9",
}


# ─────────────────────────────────────────────────────────────
# 1. 读文本（自动识别编码）
# ─────────────────────────────────────────────────────────────

def _read_text_auto(path):
    """读文本，自动尝试常见编码。

    ASMR 台本常见的编码：UTF-8（含/不含 BOM）、Shift-JIS / CP932、UTF-16。
    只按 UTF-8 读会把 Shift-JIS 读成乱码（工作区踩过），所以逐个试。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    raw = io.open(path, "rb").read()
    # BOM 先判
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8", "replace")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    for enc in ("utf-8", "cp932", "shift_jis", "euc_jp"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    # 兜底：UTF-8 替换式解码，绝不抛
    return raw.decode("utf-8", "replace")


# ─────────────────────────────────────────────────────────────
# 2. 归一化（同时保留原字符映射）
# ─────────────────────────────────────────────────────────────

def _norm_char(ch):
    """把单个原字符归一化。

    返回：
      · 一个「可参与对齐的归一化字符」（恒为单字符），或
      · ''（该字符不参与对齐：标点/空白/符号）。

    规则：全角 ASCII → 半角；全角空格 → 空格；汉字数字 → 阿拉伯数字；
    标点(P*)/符号(S*)/分隔(Z*)一律丢弃。假名、汉字、字母、数字保留。
    """
    if not ch:
        return ""
    o = ord(ch)
    # 全角 ASCII（！～）
    if 0xFF01 <= o <= 0xFF5E:
        ch = chr(o - 0xFEE0)
        o = ord(ch)
    elif o == 0x3000:            # 全角空格
        return ""
    if ch in _KANJI_NUM:
        return _KANJI_NUM[ch]
    cat = unicodedata.category(ch)
    # 字母 L*、数字 Nd、组合记号 M* 保留；其余（标点/符号/分隔）丢弃
    if cat[0] in ("L", "N", "M"):
        return ch
    return ""


def _norm_char_with_map(chars):
    """对一串原字符做归一化。

    返回 (norm_list, orig_index_list)：
      norm_list[i]        = 第 i 个归一化字符
      orig_index_list[i]  = 它在输入 chars 里的下标
    """
    norm_list = []
    orig_index = []
    for idx, ch in enumerate(chars):
        nc = _norm_char(ch)
        if nc:
            norm_list.append(nc)
            orig_index.append(idx)
    return norm_list, orig_index


# ─────────────────────────────────────────────────────────────
# 3. ASR：取 tokens → 字符级时间
# ─────────────────────────────────────────────────────────────

def _get(res, name, default=None):
    """从 dict 或对象上取字段（兼容「result 对象」与「dict」两种返回）。"""
    if res is None:
        return default
    if isinstance(res, dict):
        return res.get(name, default)
    return getattr(res, name, default)


def _extract_asr(res):
    """把 transcribe_ex / result 对象拆成 (text, tokens, starts, ends)。

    以「最终接口」为准：result 对象有 .text/.tokens/.timestamps/.durations。
    但当前 transcribe_ex 可能只给 timestamps 没有 durations，所以两者都兼容：
      · 有 durations → end = start + dur
      · 没有 → end = 下一个 token 的 start（最后一个 token 稍后兜底延展）
    """
    text = str(_get(res, "text", "") or "").strip()
    tokens = list(_get(res, "tokens", []) or [])
    starts = [float(x) for x in (_get(res, "timestamps", []) or [])]
    durs = list(_get(res, "durations", []) or [])
    n = min(len(tokens), len(starts))
    tokens = tokens[:n]
    starts = starts[:n]
    if len(durs) >= n:
        durs = [float(x) for x in durs[:n]]
    else:
        durs = []
    ends = [0.0] * n
    for i in range(n):
        if durs:
            ends[i] = starts[i] + max(0.0, durs[i])
        elif i + 1 < n:
            ends[i] = starts[i + 1]
        else:
            ends[i] = starts[i] + 0.12
    # 修正「非单调/零长」区间
    for i in range(n):
        if i + 1 < n and ends[i] < starts[i]:
            ends[i] = starts[i]
        if ends[i] <= starts[i]:
            ends[i] = starts[i] + 0.05
    return text, tokens, starts, ends


def _tokens_to_chars(tokens, starts, ends):
    """把 token 序列转成「字符级时间」[(char, start, end), ...]。

    · <0xXX> 字节回退 token：按字节累积，凑成合法 UTF-8 后再出字符；
    · 普通 token：去掉 ▁ 边界符和特殊标记，token 内多字符按宽度均摊时间。
    """
    chars = []
    bytebuf = []
    bstart = 0.0
    bend = 0.0
    for tok, s, e in zip(tokens, starts, ends):
        if not isinstance(tok, str) or tok == "":
            continue
        m = _BYTE_RE.match(tok)
        if m:
            if not bytebuf:
                bstart = s
            bytebuf.append(int(m.group(1), 16))
            bend = e
            try:
                decoded = bytes(bytebuf).decode("utf-8")
            except UnicodeDecodeError:
                continue  # 还没凑齐一个完整字符
            for c in decoded:
                chars.append((c, bstart, bend))
            bytebuf = []
            continue
        # 特殊标记（<blank>/<unk>/<s>…）跳过
        if tok.startswith("<") and tok.endswith(">"):
            continue
        t = tok.replace("\u2581", "").replace(" ", "")
        if not t:
            continue
        span = max(0.0, e - s)
        L = len(t)
        for k, c in enumerate(t):
            cs = s + span * k / L
            ce = s + span * (k + 1) / L
            chars.append((c, cs, ce))
    return chars


def _run_asr(audio_path, engine=None, num_threads=None, hotwords=None):
    """跑识别，返回 (text, [(char,start,end), ...])。

    优先用 asr_engine.load_engine()（Haas-ja，失败自动回退 SenseVoice）。
    若引擎没有逐 token 时间（老接口），字符时间退化为空列表，
    由上层用「全片均匀」兜底（精度会很差，但不会崩）。
    """
    import asr_engine

    if engine is None:
        engine, note = asr_engine.load_engine(
            num_threads=num_threads, hotwords=hotwords)
        print("[对齐] 识别引擎：%s" % note, flush=True)

    res = None
    if hasattr(engine, "transcribe_ex"):
        res = engine.transcribe_ex(audio_path)
    elif hasattr(engine, "transcribe"):
        res = engine.transcribe(audio_path)
        # 老接口只回字符串 → 没有逐 token 时间
        if isinstance(res, str):
            return res.strip(), []
    else:
        raise RuntimeError("识别引擎既无 transcribe_ex 也无 transcribe")

    text, tokens, starts, ends = _extract_asr(res)
    if not text:
        text = "".join(t for t, _s, _e in _tokens_to_chars(tokens, starts, ends))
    chars = _tokens_to_chars(tokens, starts, ends)
    return text, chars


# ─────────────────────────────────────────────────────────────
# 4. Levenshtein 编辑距离 DP 对齐（Hirschberg，线性空间）
# ─────────────────────────────────────────────────────────────

def _last_row(a, b):
    """DP 的最后一排：把 a 全对齐到 b 的每个前缀的最小编辑距离。"""
    lb = len(b)
    prev = list(range(lb + 1))
    for ca in a:
        cur = [0] * (lb + 1)
        cur[0] = prev[0] + 1
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            v = prev[j - 1] + cost       # 替换/匹配
            x = prev[j] + 1              # 删除 a
            if x < v:
                v = x
            y = cur[j - 1] + 1           # 插入 b
            if y < v:
                v = y
            cur[j] = v
        prev = cur
    return prev


def _align_one(a0, b):
    """a 只剩一个字符时的对齐（返回相对下标对，gap 用 -1）。"""
    lb = len(b)
    jm = -1
    for j in range(lb):
        if b[j] == a0:
            jm = j
            break
    pairs = []
    if jm < 0:
        if lb == 0:
            return [(0, -1)]
        pairs.append((0, 0))             # 替换到 b[0]
        for j in range(1, lb):
            pairs.append((-1, j))
        return pairs
    for j in range(0, jm):
        pairs.append((-1, j))
    pairs.append((0, jm))
    for j in range(jm + 1, lb):
        pairs.append((-1, j))
    return pairs


def _hirschberg(a, b):
    """Hirschberg 分治求全局对齐路径。

    返回 (i, j) 列表：i 为 a 下标、j 为 b 下标，gap 记 -1。
    每个 a 下标恰好出现一次（保证「每个台本归一化字符都有归属」）。
    """
    la, lb = len(a), len(b)
    if la == 0:
        return [(-1, j) for j in range(lb)]
    if lb == 0:
        return [(i, -1) for i in range(la)]
    if la == 1:
        return _align_one(a[0], b)

    mid = la // 2
    left = _last_row(a[:mid], b)
    right = _last_row(a[mid:][::-1], b[::-1])
    best = None
    kbest = 0
    for k in range(lb + 1):
        v = left[k] + right[lb - k]
        if best is None or v < best:
            best = v
            kbest = k
    L = _hirschberg(a[:mid], b[:kbest])
    R = _hirschberg(a[mid:], b[kbest:])
    res = list(L)
    for (i, j) in R:
        res.append((i + mid if i != -1 else -1,
                    j + kbest if j != -1 else -1))
    return res


def _align_difflib(a, b):
    """超大输入兜底（n·m 太大时）：difflib 匹配块 + replace 段按比例对齐。

    只在序列极长时才走这里（Hirschberg 太慢），精度略降但可用。
    """
    import difflib

    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    s2a = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                s2a[i1 + k] = j1 + k
        elif tag == "replace":
            m = min(i2 - i1, j2 - j1)
            for k in range(m):
                s2a[i1 + k] = j1 + k
    return s2a


def _align_norm(norm_script, norm_asr):
    """归一化字符序列对齐，返回 {script_norm_idx: asr_norm_idx}。"""
    la, lb = len(norm_script), len(norm_asr)
    if la == 0 or lb == 0:
        return {}
    LIMIT = 12_000_000
    if la * lb > LIMIT:
        print("[对齐] 序列较大(%d×%d)，改用 difflib 加速路径" % (la, lb), flush=True)
        return _align_difflib(norm_script, norm_asr)
    pairs = _hirschberg(norm_script, norm_asr)
    s2a = {}
    for (i, j) in pairs:
        if i != -1 and j != -1:
            s2a[i] = j
    return s2a


# ─────────────────────────────────────────────────────────────
# 5. 能量 VAD（无需新模型；用于插值的边界约束）
# ─────────────────────────────────────────────────────────────

def _audio_info(path):
    """返回 (duration_sec, mono_float32_array or None)。失败返回 (None, None)。"""
    try:
        import soundfile as sf
        import numpy as np
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        dur = float(len(data)) / float(sr) if sr else None
        return dur, data, sr
    except Exception:
        return None, None, None


def _energy_vad(data, sr, hop=0.02, rel=0.12, min_gap=0.35, min_seg=0.15):
    """极简能量 VAD：按 20ms 帧求 RMS，阈值取全局分位数，合并相邻语音帧。

    只用于「ASR 漏句」插值时的边界约束，不追求精度。失败返回 []。
    """
    if data is None or sr is None:
        return []
    try:
        import numpy as np
    except Exception:
        return []
    n = len(data)
    if n == 0:
        return []
    win = max(1, int(sr * hop))
    nframes = n // win
    if nframes <= 0:
        return []
    frames = data[: nframes * win].reshape(nframes, win)
    rms = np.sqrt((frames * frames).mean(axis=1) + 1e-12)
    # 阈值：相对峰值的一个比例，且有绝对下限，避免整段静音时全判语音
    peak = float(np.percentile(rms, 95)) or float(rms.max()) or 1e-6
    thr = max(peak * rel, 1e-4)
    active = rms > thr
    segs = []
    i = 0
    while i < nframes:
        if active[i]:
            j = i
            while j + 1 < nframes and active[j + 1]:
                j += 1
            segs.append([i * hop, (j + 1) * hop])
            i = j + 1
        else:
            i += 1
    # 合并小间隙、去掉过短段
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    merged = [[s, e] for s, e in merged if e - s >= min_seg]
    return merged


# ─────────────────────────────────────────────────────────────
# 6. 时间赋值 + 漏识别插值
# ─────────────────────────────────────────────────────────────

def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.12
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _interpolate(times, n, audio_dur, vad_segs):
    """把 times 里的 None（ASR 漏识别的台本字符）用前后锚点线性插值填满。

    times: list，元素为 (start,end) 或 None，长度 n（原地修改并返回）
    策略：
      · 锚点之间：把 [前一 end, 后一 start] 按字符数均分；
      · 首部（第一个锚点之前）：从首锚点 start 往前按平均字长铺，左边界用 VAD/0 夹住；
      · 尾部（最后锚点之后）：从末锚点 end 往后按平均字长铺，右边界用 VAD/音频时长 夹住；
      · 全程无锚点：整段均匀铺（给不了精确对齐时的兜底）。
    """
    anchors = [i for i in range(n) if times[i] is not None]
    if n == 0:
        return times

    if not anchors:
        dur = audio_dur if audio_dur and audio_dur > 0 else max(n * 0.15, 0.5)
        step = dur / n
        for i in range(n):
            times[i] = (i * step, (i + 1) * step)
        return times

    durs = [times[i][1] - times[i][0] for i in anchors
            if times[i][1] > times[i][0]]
    avg = _median(durs) if durs else 0.12
    if avg <= 0:
        avg = 0.12

    def _vad_floor(t):
        """t 之前（含附近）最近一个 VAD 语音段的起点；找不到返回 0。"""
        best = 0.0
        for s, e in vad_segs or []:
            if s <= t + 0.05:
                best = s
        return best

    def _vad_ceil(t):
        """t 之后最近一个 VAD 语音段的终点；找不到返回 audio_dur。"""
        cand = []
        for s, e in vad_segs or []:
            if e >= t - 0.05:
                cand.append(e)
        if cand:
            return min(cand)
        return audio_dur if audio_dur else t + avg * n

    # 首部
    first = anchors[0]
    if first > 0:
        end0 = times[first][0]
        raw_start = end0 - first * avg
        low = _vad_floor(end0) if vad_segs else 0.0
        start0 = max(low, raw_start, 0.0)
        # 若 VAD 起点比 raw_start 大太多，就贴着 VAD 起点，内部再均分
        if end0 - start0 <= 0:
            start0 = max(0.0, end0 - first * 0.05)
        step = (end0 - start0) / first if first else avg
        for k in range(first):
            times[k] = (start0 + k * step, start0 + (k + 1) * step)

    # 锚点之间
    for a, b in zip(anchors, anchors[1:]):
        gap = b - a - 1
        if gap <= 0:
            continue
        s0 = times[a][1]
        e1 = times[b][0]
        if e1 <= s0:
            e1 = s0 + gap * avg
        step = (e1 - s0) / gap
        for k in range(gap):
            st = s0 + k * step
            times[a + 1 + k] = (st, st + step)

    # 尾部：默认按平均字长自然外延；有 VAD 时用最近语音端点撑开，但不越过音频时长
    last = anchors[-1]
    if last < n - 1:
        gap = n - 1 - last
        s0 = times[last][1]
        natural = s0 + gap * avg
        e1 = natural
        if vad_segs:
            ceil = _vad_ceil(s0)
            if ceil > e1:
                e1 = ceil
        if audio_dur:
            e1 = min(e1, max(audio_dur, s0 + 0.05))
        if e1 <= s0:
            e1 = s0 + gap * avg
        step = (e1 - s0) / gap
        for k in range(gap):
            st = s0 + k * step
            times[last + 1 + k] = (st, st + step)

    return times


# ─────────────────────────────────────────────────────────────
# 7. 按行/句聚合字幕
# ─────────────────────────────────────────────────────────────

def _segment_line(recs, a, b, max_chars):
    """把一行（全局下标 [a,b)）切成若干字幕段，返回 [(a1,b1), ...]。

    先按强标点断句；单句超过 max_chars 时再按弱标点/硬切细分。
    """
    if b <= a:
        return []
    # 1) 按强标点断句（标点归前一句）
    sentences = []
    cur = a
    for i in range(a, b):
        ch = recs[i][1]
        if ch in _STRONG_PUNCT:
            sentences.append((cur, i + 1))
            cur = i + 1
    if cur < b:
        sentences.append((cur, b))

    # 2) 超长句再切
    out = []
    for s, e in sentences:
        if e - s <= max_chars:
            out.append((s, e))
            continue
        p = s
        while e - p > max_chars:
            hard = p + max_chars
            cut = -1
            for i in range(hard, p + max(1, max_chars // 3), -1):
                if recs[i][1] in _WEAK_PUNCT:
                    cut = i + 1
                    break
            if cut < 0:
                cut = hard
            out.append((p, cut))
            p = cut
        if p < e:
            out.append((p, e))
    return out


def _build_cues(recs, line_ranges, times, max_line_chars):
    """按台本行/句聚合出 [(start, end, text), ...]，并做单调不重叠修正。"""
    cues = []
    for (s, e) in line_ranges:
        for a, b in _segment_line(recs, s, e, max_line_chars):
            seg_times = [times[k] for k in range(a, b) if times[k] is not None]
            if not seg_times:
                continue
            start = min(t[0] for t in seg_times)
            end = max(t[1] for t in seg_times)
            text = "".join(recs[k][1] for k in range(a, b)).strip()
            if not text:
                continue
            cues.append([start, end, text])

    # 单调不重叠 + 最小时长
    prev_end = 0.0
    for c in cues:
        if c[0] < prev_end:
            c[0] = prev_end
        if c[1] <= c[0]:
            c[1] = c[0] + 0.20
        prev_end = c[1]
    return [(a, b, t) for a, b, t in cues]


# ─────────────────────────────────────────────────────────────
# 8. 写出 VTT / SRT
# ─────────────────────────────────────────────────────────────

def _vtt_time(t):
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d.%03d" % (h, m, s, ms)


def _srt_time(t):
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d,%03d" % (h, m, s, ms)


def _ensure_dir(path):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            pass


def write_vtt(path, cues):
    """写 WebVTT。UTF-8 无 BOM、LF 换行。"""
    _ensure_dir(path)
    out = ["WEBVTT", ""]
    for i, (a, b, text) in enumerate(cues, 1):
        out.append(str(i))
        out.append("%s --> %s" % (_vtt_time(a), _vtt_time(b)))
        out.append(text)
        out.append("")
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


def write_srt(path, cues):
    """写 SRT（可选）。"""
    _ensure_dir(path)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, (a, b, text) in enumerate(cues, 1):
            if b < a:
                b = a
            f.write("%d\n%s --> %s\n%s\n\n"
                    % (i, _srt_time(a), _srt_time(b), text))


# ─────────────────────────────────────────────────────────────
# 9. 翻译（可选，失败优雅降级）
# ─────────────────────────────────────────────────────────────

def _build_translator(glossary_stem=None, translate_port=None):
    """构造翻译回调。拿不到可用后端时返回 None（上层就不翻译）。

    复用 light_translate：
      · 若配置了云端（环境变量 ASMR_LLM_BASE），translate() 直连云端；
      · 否则需要一个运行中的本地 llama-server，端口取 translate_port /
        ASMR_TRANSLATE_PORT / ASMR_LLM_PORT / ASMR_PORT。
    任何失败都返回 None / 逐句降级，绝不让对齐整体失败。
    """
    try:
        import light_translate as lt
    except Exception as e:
        print("[翻译] 导入 light_translate 失败，降级为不翻译：%s" % e, flush=True)
        return None

    port = 0
    if not getattr(lt, "_ENDPOINT", ""):
        p = (translate_port
             or os.environ.get("ASMR_TRANSLATE_PORT")
             or os.environ.get("ASMR_LLM_PORT")
             or os.environ.get("ASMR_PORT"))
        if not p:
            print("[翻译] 无云端端点、未提供本地端口，降级为不翻译", flush=True)
            return None
        try:
            port = int(p)
        except (TypeError, ValueError):
            print("[翻译] 端口无效 %r，降级为不翻译" % (p,), flush=True)
            return None
        try:
            if not lt.wait_health(port, timeout=2):
                print("[翻译] 端口 %d 无健康响应，降级为不翻译" % port, flush=True)
                return None
        except Exception:
            pass

    glossary = []
    try:
        glossary = lt.load_glossary(glossary_stem or "")
    except Exception:
        glossary = []

    def _tr(text):
        return lt.translate(port, text, glossary)

    return _tr


def _translate_cues(cues, translator):
    """把每句日文译成中文。任何一句失败就保留该句日文（逐句降级）。"""
    out = []
    ok = 0
    for a, b, text in cues:
        zh = ""
        try:
            zh = (translator(text) or "").strip()
        except Exception as e:
            print("  [翻译] 该句失败，保留日文：%s | %s"
                  % (text[:18], str(e)[:60]), flush=True)
        if zh:
            out.append((a, b, zh))
            ok += 1
        else:
            out.append((a, b, text))
    print("[翻译] 成功 %d/%d 句" % (ok, len(cues)), flush=True)
    return out


# ─────────────────────────────────────────────────────────────
# 10. 主入口
# ─────────────────────────────────────────────────────────────

def align(script_path, audio_path, out_path, translate=False, *,
          srt=False, max_line_chars=42, num_threads=None, hotwords=None,
          use_vad=True, glossary_stem=None, translate_port=None):
    """台本强制对齐主函数。

    参数：
        script_path  日文台本 .txt（自动识别编码）
        audio_path   音频（wav/flac/…，soundfile 能读、16k 最佳）
        out_path     输出 .vtt 路径
        translate    True 时调用 light_translate 译成中文（失败降级为日文）
        其余为可选微调项

    返回：[(start_sec, end_sec, text), ...]
    """
    print("[对齐] 台本：%s" % script_path, flush=True)
    print("[对齐] 音频：%s" % audio_path, flush=True)

    # 1) 读台本 → 逐字符记录 + 行边界
    text = _read_text_auto(script_path)
    raw_lines = [ln for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError("台本为空：%s" % script_path)
    recs = []            # [(line_idx, ch), ...] 全局顺序
    line_ranges = []     # [(start_gidx, end_gidx), ...]
    for li, ln in enumerate(raw_lines):
        s = len(recs)
        for ch in ln:
            recs.append((li, ch))
        line_ranges.append((s, len(recs)))
    print("[对齐] 台本 %d 行 / %d 字符" % (len(raw_lines), len(recs)), flush=True)

    # 2) ASR → 字符级时间
    asr_text, asr_chars = _run_asr(
        audio_path, num_threads=num_threads, hotwords=hotwords)
    print("[对齐] ASR 文本 %d 字 / 带时间字符 %d 个"
          % (len(asr_text), len(asr_chars)), flush=True)

    # 3) 归一化（保留映射）
    script_chars = [ch for _li, ch in recs]
    norm_script, norm_gidx = _norm_char_with_map(script_chars)

    asr_norm = []            # 归一化字符
    asr_norm_times = []      # 对应 (start,end)
    for ch, s, e in asr_chars:
        nc = _norm_char(ch)
        if nc:
            asr_norm.append(nc)
            asr_norm_times.append((s, e))
    print("[对齐] 归一化：台本 %d / ASR %d" % (len(norm_script), len(asr_norm)),
          flush=True)

    # 4) Levenshtein DP 对齐 → 台本归一化下标 → ASR 归一化下标
    s2a = _align_norm(norm_script, asr_norm)
    matched = sum(1 for i in range(len(norm_script)) if i in s2a)
    print("[对齐] 命中 %d/%d 台本字符（%.1f%%）"
          % (matched, len(norm_script),
             100.0 * matched / max(1, len(norm_script))), flush=True)

    # 5) 把时间搬回原台本字符
    n = len(recs)
    times = [None] * n
    for si, gi in enumerate(norm_gidx):
        j = s2a.get(si)
        if j is not None and j < len(asr_norm_times):
            times[gi] = asr_norm_times[j]

    # 6) 音频时长 & VAD（供插值边界约束）
    audio_dur, data, sr = _audio_info(audio_path)
    vad_segs = []
    if use_vad:
        vad_segs = _energy_vad(data, sr)
        if vad_segs:
            print("[对齐] 能量VAD %d 段" % len(vad_segs), flush=True)
    if audio_dur is None and asr_chars:
        audio_dur = max(e for _c, _s, e in asr_chars) + 0.5
    if audio_dur is None:
        audio_dur = max(n * 0.15, 1.0)

    # 7) 漏识别插值
    _interpolate(times, n, audio_dur, vad_segs)

    # 8) 聚合字幕
    cues = _build_cues(recs, line_ranges, times, max_line_chars)
    print("[对齐] 生成 %d 条字幕" % len(cues), flush=True)

    # 9) 可选翻译
    if translate:
        tr = _build_translator(glossary_stem=glossary_stem,
                               translate_port=translate_port)
        if tr is not None:
            cues = _translate_cues(cues, tr)
        else:
            print("[翻译] 后端不可用，输出保留日文原文", flush=True)

    # 10) 写文件
    write_vtt(out_path, cues)
    print("[对齐] 已写：%s" % out_path, flush=True)
    if srt:
        srt_path = os.path.splitext(out_path)[0] + ".srt"
        write_srt(srt_path, cues)
        print("[对齐] 已写：%s" % srt_path, flush=True)

    return cues


# ─────────────────────────────────────────────────────────────
# 11. CLI
# ─────────────────────────────────────────────────────────────

def _parse_argv(argv):
    """极简参数解析（不引入 argparse 之外的东西也行；这里用 argparse 更稳）。"""
    import argparse

    ap = argparse.ArgumentParser(
        description="台本强制对齐：日文台本 .txt + 音频 → 带时间轴字幕 .vtt")
    ap.add_argument("--script", required=True, help="日文台本 .txt")
    ap.add_argument("--audio", required=True, help="音频文件（wav/flac/…）")
    ap.add_argument("--out", required=True, help="输出 .vtt 路径")
    ap.add_argument("--translate", action="store_true",
                    help="调用 light_translate 译成中文（失败降级为日文）")
    ap.add_argument("--srt", action="store_true", help="同时输出同名 .srt")
    ap.add_argument("--max-line-chars", type=int, default=42,
                    help="单条字幕最大字符数（超长行会再切句）")
    ap.add_argument("--threads", type=int, default=None,
                    help="ASR 线程数（默认按核数自动）")
    ap.add_argument("--no-vad", action="store_true",
                    help="关闭能量 VAD（插值只用前后锚点）")
    ap.add_argument("--glossary", default=None,
                    help="术语表 stem（传给 light_translate.load_glossary）")
    ap.add_argument("--translate-port", type=int, default=None,
                    help="本地 llama-server 端口（--translate 且走本地时）")
    ap.add_argument("--device", default=None,
                    help="兼容占位参数（ASR 恒走 CPU，此值忽略）")
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_argv(sys.argv[1:] if argv is None else argv)
    if args.device is not None:
        print("[对齐] 提示：--device 仅作兼容占位，ASR 恒走 CPU", flush=True)
    align(
        args.script, args.audio, args.out,
        translate=args.translate,
        srt=args.srt,
        max_line_chars=args.max_line_chars,
        num_threads=args.threads,
        use_vad=not args.no_vad,
        glossary_stem=args.glossary,
        translate_port=args.translate_port,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
