"""v1.7：只分离 VAD 圈出的语音段。

输入：0pre\\*.flac（原始音频）+ 2vad\\*.vad.json（VAD 段）
输出：1audio\\<name>_(Vocals)_...wav（完整长度，静音处补零）

流程（每个文件）：
  ① 读 VAD 段
  ② 按段拼接原始音频 → 临时 concat.flac
  ③ 分离 concat.flac → 人声
  ④ 把人声按段填回原长度（静音补零）
  ⑤ 删除临时文件

为什么这样能快：
  实测语音只占音频的 15%~42%，而分离耗时和音频长度严格成正比。
  12 分钟视频：分离 65s → 9.45s（省 85%）
  30 分钟音声：分离 122s → 52s（省 57%）

为什么填回原长度：
  Whisper 需要完整的上下文，而且下游的分段识别依赖原始时间轴。
  填回去之后时间轴天然正确，识别环节不用做任何映射。
"""
import glob
import json
import os
import sys
import tempfile
import time

# ★ 内置 ffmpeg 优先（不能靠联网下载，也不能靠系统 PATH）
_ff_dir = os.path.dirname(sys.executable)
_ff_dir = os.path.join(_ff_dir, "ffmpeg")
if os.path.isfile(os.path.join(_ff_dir, "ffmpeg.exe")):
    os.environ["PATH"] = _ff_dir + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import soundfile as sf
import torch
from audio_separator.separator import Separator

from settings import config
from events import emit

# ── C1 结构化进度（@@PJ@@）────────────────────────────────────
# 只【额外】打印一行机读进度，不改动任何现有 stdout/stderr 行、退出码与产物。
# 开关 ASMR_PROGRESS_JSON（默认 1）；pct 单调不减；同一进程每 2 秒最多一行。
import json as _pj_json
import time as _pj_time

_PJ_ENABLED = os.environ.get("ASMR_PROGRESS_JSON", "1").strip().lower() \
    not in ("0", "false", "off", "no", "")
_PJ_T0 = _pj_time.time()
_PJ_EST = float(os.environ.get("ASMR_PROGRESS_EST", "0") or 0)
_PJ_LAST_T = 0.0
_PJ_LAST_PCT = -1.0


def _pj(stage, cur, total, msg="", pct=None, force=False, min_interval=2.0):
    global _PJ_LAST_T, _PJ_LAST_PCT
    if not _PJ_ENABLED:
        return
    _now = _pj_time.time()
    if (not force) and (_now - _PJ_LAST_T) < min_interval:
        return
    try:
        _cur = int(cur)
        _tot = int(total)
    except Exception:
        return
    if pct is None:
        if _tot > 0:
            pct = _cur / _tot * 100.0
        else:
            _el = _now - _PJ_T0
            pct = min(99.0, _el / _PJ_EST * 100.0) if _PJ_EST > 0 else 0.0
    try:
        pct = float(pct)
    except Exception:
        pct = 0.0
    if pct < _PJ_LAST_PCT:
        pct = _PJ_LAST_PCT
    if pct > 100.0:
        pct = 100.0
    if pct < 0.0:
        pct = 0.0
    _PJ_LAST_T = _now
    _PJ_LAST_PCT = pct
    try:
        _line = _pj_json.dumps(
            {"stage": stage, "cur": _cur, "total": _tot,
             "pct": round(pct, 1), "msg": msg},
            ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return
    print("@@PJ@@ " + _line, flush=True)

# ── 心跳：让界面能看到"还在跑" ──
import threading as _ht
import time as _hb_time


class Heartbeat:
    def __init__(self, label):
        self.label = label
        self._stop = _ht.Event()
        self._t0 = _hb_time.time()
        self._thread = _ht.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(3):
            print(f"  [等待] {self.label} 已用 {_hb_time.time() - self._t0:.0f} 秒 ...", flush=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        return False


# ── 磁盘检查（保留原有防御）──
import shutil as _shutil_disk

_GB = 1024 ** 3
_PER_FILE_GB = 2.7
_SAFETY = 1.3
# 容差：剩余空间和预估需求只差一点点时不判死。
# 实测踩过 —— 界面打印「需要 3.5 GB，当前可用 3.5 GB」却当场中止，
# 因为底下是 3.51 对 3.48，只差 30 MB；四舍五入到一位小数后用户
# 根本看不出差别，只会觉得程序无缘无故不让跑。
# 0.3 GB 的容差足够吸收「刚好卡在临界点」的情况，而真正的空间不足
# （差几百 MB 以上）照样拦得住。
_TOLERANCE_GB = 0.3

try:
    _n_files = len([
        f for f in os.listdir(config["path"]["pre"])
        if f.lower().endswith((".flac", ".wav", ".mp3"))
    ]) or 1
    _need_gb = _n_files * _PER_FILE_GB * _SAFETY
    _work_root = os.path.abspath(".")
    _free_gb = _shutil_disk.disk_usage(_work_root).free / _GB
    print(f"磁盘检查: 待处理 {_n_files} 个，预计需要 {_need_gb:.2f} GB，当前可用 {_free_gb:.2f} GB")
    if _free_gb + _TOLERANCE_GB < _need_gb:
        print("=" * 60)
        print("[中止] 磁盘空间不足")
        print(f"       需要约 {_need_gb:.2f} GB，可用 {_free_gb:.2f} GB"
              f"（还差 {_need_gb - _free_gb:.2f} GB）")
        print("=" * 60)
        sys.exit(1)
except SystemExit:
    raise
except Exception as _e:
    print(f"  [警告] 磁盘检查失败（{_e}），继续执行")


# ══════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════
def _memory_status():
    """读 Win32 GlobalMemoryStatusEx，返回 (可用物理, 还可提交) 字节数。

    读不到返回 (0, 0)。不依赖 psutil（env 里没装 psutil）。

    ★ 为什么必须看「还可提交」而不是「可用物理」：
      2026-10-31 实测（26:55 素材、RTX 5070）分离阶段
        WorkingSet 峰值 3.09 GB
        Commit     峰值 7.06 GB   ← 是工作集的 2.3 倍
      PyTorch/CUDA 进程会大量 reserve（CUDA 上下文、权重缓冲、
      中间 tensor），这些**不驻留物理内存但占提交额度**。
      判定能不能跑必须用提交额度：Windows 上 malloc 失败
      （DefaultCPUAllocator: not enough memory）几乎都是
      提交量到达 物理内存 + 页文件 的上限，而不是物理内存不够。
    """
    try:
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            # ullAvailPageFile 就是「还能再提交多少」，这是硬上限
            return int(st.ullAvailPhys), int(st.ullAvailPageFile)
    except Exception:
        pass
    return 0, 0


def available_ram_bytes():
    """返回系统当前可用物理内存（字节），读不到返回 0。"""
    return _memory_status()[0]


def available_commit_bytes():
    """返回系统当前还能提交的内存（字节），读不到返回 0。"""
    return _memory_status()[1]


def load_vad_segments(flac_path):
    """读同名的 .vad.json。

    返回值区分三种情况（很重要，别再合并成 None）：
      None   → 没有 VAD 文件（漏跑第2步？）→ 退回整段分离兜底
      []     → VAD 文件存在但 0 段语音（纯 BGM / 全静音）→ 直接跳过
      非空   → 正常语音段
    """
    base = os.path.splitext(os.path.basename(flac_path))[0]
    p = os.path.join(config["path"]["vad"], base + ".vad.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        segs = [(float(a), float(b)) for a, b in d.get("segments", [])]
        return segs  # 空列表 = 确认没有人声
    except Exception as e:
        print(f"  [警告] 读 VAD 段失败（{e}），退回整段分离")
        return None


def read_audio(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data, sr


_SEP_MIN_SAMPLES_CACHE = {}


def _sep_min_samples(sr):
    """分离模型能接受的最短长度（样本数）。见 write_flac 的注释。"""
    if sr in _SEP_MIN_SAMPLES_CACHE:
        return _SEP_MIN_SAMPLES_CACHE[sr]
    # chunk_size = stft_hop_length(441) × (dim_t 801 - 1) = 352,800 采样
    # = 8.00 秒 @44.1k。留一点余量，按 9 秒算。
    n = int(sr * 9.0)
    _SEP_MIN_SAMPLES_CACHE[sr] = n
    return n


def write_flac(path, data, sr):
    """写 FLAC，并把过短的音频补零到模型能吃的最短长度。

    ★ v1.40.9 修 `audio_separator` 的一个真缺陷：**输入短于一个 chunk 必崩**。

      现象（用户 m28070 + `_运行日志.txt` 实证）：
        hhd800.com@FC2-PPV-4679178_3   VAD 只圈出 2.3 秒（占 1.4%）
        Failed to process file: The size of tensor a (0) must match the
        size of tensor b (100989) at non-singleton dimension 2

      机理（mdxc_separator.py:311-330）：
        chunk_size = stft_hop(441) × (dim_t 801 - 1) = 352,800 采样 = 8.0 秒
        循环里：
            part = mix[:, i : i + chunk_size]
            length = part.shape[-1]
            if i + chunk_size > mix.shape[1]:
                part = mix[:, -chunk_size:]   # ← 负索引
                length = chunk_size           # ← 写死成 chunk_size
        音频只有 100,989 采样（2.29 秒）时，`mix[:, -352800:]` 只能取到
        全部 100,989 个，但 length 仍是 352,800 → 后面 reshape/overlap-add
        时维度对不上 → "tensor a (0)"。

      ★ 试过但没用：把 mdxc_params 的 segment_size 从 256 改成 801（与模型
        yaml 的 dim_t 一致）—— 实测照样崩，报同样的错。所以别再去调那个参数，
        根子在库的分块代码不接受「音频比 chunk 短」。

      正解：喂给分离器之前把音频补零到 >= 一个 chunk。
        补的是静音，分离出来仍是静音，不影响人声内容；下游
        write_vocals_expanded 只取前 len(lens) 段填回原时间轴，多出来的
        尾部会被丢掉，所以补零对结果无副作用。
    """
    import numpy as _np
    try:
        _n = len(data)
        _need = _sep_min_samples(sr)
        if _n < _need:
            _pad_shape = (_need - _n,) + (tuple(data.shape[1:]) if data.ndim > 1 else ())
            if data.ndim > 1:
                _pad = _np.zeros(_pad_shape, dtype=data.dtype)
                data = _np.concatenate([data, _pad], axis=0)
            else:
                _pad = _np.zeros(_pad_shape, dtype=data.dtype)
                data = _np.concatenate([data, _pad])
    except Exception:
        pass
    sf.write(path, data, sr, subtype="PCM_24")


def concat_by_segments(data, sr, segs):
    """按段拼接。返回 (拼接后的数组, 每段的实际长度样本数)"""
    chunks = []
    lens = []
    total = len(data)
    for s, e in segs:
        a = int(s * sr)
        b = min(int(e * sr), total)
        if b <= a:
            lens.append(0)
            continue
        chunk = data[a:b]
        chunks.append(chunk)
        lens.append(len(chunk))
    if not chunks:
        return None, []
    return np.concatenate(chunks, axis=0), lens


def concat_by_segments_partial(path, sr_hint, segs, total_len):
    """concat_by_segments 的分段读版本：不整段载入音频。

    原来 read_audio 一次性把整段读进内存（2 小时 48k 立体声 float32
    就是 1.3 GB），但这里其实只用得到 VAD 圈出的那 15%~40%。
    soundfile 支持 start/stop 局部读，按段读再拼接，峰值内存只和
    【语音总长】有关，和文件总长无关。

    返回 (拼接数组, 每段样本数)，与 concat_by_segments 一致。
    """
    chunks = []
    lens = []
    for s, e in segs:
        a = int(s * sr_hint)
        b = min(int(e * sr_hint), total_len)
        if b <= a:
            lens.append(0)
            continue
        chunk, _sr = sf.read(path, start=a, stop=b, dtype="float32",
                             always_2d=True)
        lens.append(len(chunk))
        chunks.append(chunk)
    if not chunks:
        return None, []
    return np.concatenate(chunks, axis=0), lens


def write_vocals_expanded(dst, segs, lens, sr, total_len, n_ch, voc_path):
    """单批填回（保留旧签名，内部走多批核心）。"""
    write_vocals_batches(dst, [(segs, lens, voc_path)], sr, total_len, n_ch)
    return total_len


def write_vocals_batches(dst, batches, sr, total_len, n_ch):
    """把人声按 VAD 段填回原长度并【逐块写出】，不在内存里攒整段。

    batches: [(该批段, 该批 lens, 该批人声 wav 路径), ...]，按时间顺序。

    原来 expand_with_sr 会 np.zeros((total_len, ch)) —— 又是一份
    和整段音频同样大的数组（2 小时 = 1.3 GB），加上 read 回来的
    人声、sf.write 内部转换，三份叠着走。

    这里改成：预开 PCM_16 输出，按段「读人声片段 → 写静音间隙 →
    写本段」流式推进。峰值内存只和【单批语音长】有关，和文件总长无关。

    语义与 expand_with_sr 完全一致：
      · lens[i] == 0 的段跳过（不写内容，间隙自然由静音补齐）
      · 段间重叠时后段覆盖前段已写内容（seek 回去重写）
      · 声道数不符时复制或截断
    批与批之间不重叠（plan_batches 保证），每批人声游标独立归零。
    """
    written = 0   # 输出里已写到的样本位置
    with sf.SoundFile(dst, mode="w", samplerate=sr, channels=n_ch,
                      subtype="PCM_16", format="WAV") as of:
        for segs_i, lens_i, voc_path in batches:
            info = sf.info(voc_path)
            v_total = info.frames
            if info.samplerate != sr:
                # 人声文件只含【该批】语音段，整读重采样的开销只随批语音长
                # 增长，可以接受 —— 要避免的是整段原音频（随文件总长增长）。
                vd, vsr = sf.read(voc_path, dtype="float32", always_2d=True)
                _idx = np.linspace(0, len(vd) - 1,
                                   int(len(vd) / vsr * sr)).astype(np.int64)
                vd = vd[_idx]
                v_avail = len(vd)
                vf = None
            else:
                vd = None
                v_avail = v_total
                vf = sf.SoundFile(voc_path, "r")
            pos = 0   # 该批人声里的读取游标
            try:
                for (s, e), n in zip(segs_i, lens_i):
                    if n <= 0:
                        continue
                    a = int(s * sr)
                    b = min(a + n, total_len)
                    n2 = min(b - a, v_avail - pos)
                    if n2 <= 0:
                        break
                    if vf is None:
                        chunk = vd[pos:pos + n2]
                    else:
                        vf.seek(pos)
                        chunk = vf.read(n2, dtype="float32", always_2d=True)
                    pos += n2
                    if chunk.shape[1] != n_ch:
                        if chunk.shape[1] == 1:
                            chunk = np.repeat(chunk, n_ch, axis=1)
                        else:
                            chunk = chunk[:, :n_ch]
                    chunk = np.ascontiguousarray(chunk)
                    # 间隙补静音（先 seek 回已写末尾，再顺序写，避免跳跃写）
                    if a > written:
                        of.seek(written)
                        of.write(np.zeros((a - written, n_ch), dtype="float32"))
                        written = a
                    # 重叠时 a < written：seek 回去覆盖，语义同旧版。
                    # plan_batches 保证重叠段同批，跨批之间不会发生覆盖。
                    of.seek(a)
                    of.write(chunk)
                    written = max(written, a + len(chunk))
            finally:
                if vf is not None:
                    vf.close()
        # 尾部补静音到原长度
        if written < total_len:
            of.seek(written)
            of.write(np.zeros((total_len - written, n_ch), dtype="float32"))
    return total_len


def plan_batches(segs, avail_bytes):
    """按可用提交额度决定分几批分离。

    ★ v1.30.2 实测拟合（RTX 5070 同机、流式化之后，分离净增提交内存
      vs 语音总长）：
        语音   56.5s → 净增 5.70 GB
        语音  534.5s → 净增 6.76 GB
      斜率 ≈ 2.2 MB/s（语音），基线 ≈ 5.5 GB。
      文件总长项（旧公式 1.2 MB/s × dur）已被「局部读 + 流式写」消掉。

    进到这里时基线（模型 + CUDA 上下文）已经付掉了，批预算只算增量：
        每批语音上限 = (还可提交 - 0.8 GB 安全余量) × 0.85 / 2.2 MB/s
    额度充足时返回单批 —— 行为与不切完全一致。

    重叠的 VAD 段强制同批：跨批重叠会让「后段覆盖前段」的语义失效。

    ASMR_SEP_BATCH_SEC 环境变量可强制批上限（测试多批路径用）。
    """
    # ★ v1.30.2 修正：这里的 avail 是【文件处理时】的额度，而模型加载
    #   （5.5 GB 基线）在批开始之前就已经付掉了 —— 预算不能再扣一次基线，
    #   否则可用 7 GB 的机器会被算成只能放 0.7 GB 语音，明明分批能救
    #   却被误杀。每批真正要预留的是：
    #       该批语音 × 2.2 MB/s（分离内部张量，实测斜率）
    #       + 0.5 GB 安全余量（拼接数组、flac 编解码缓冲）
    #   批下限 60 秒：再切小每批固定开销占比过高，而且 BS-RoFormer
    #   对 1~2 秒级音频本身会崩（见 MIN_SPEECH_SEC 注释）。
    per_sec = 2.2 * 1024 * 1024
    cap_sec = 0.0
    if avail_bytes:
        cap_sec = max(0.0, avail_bytes - int(0.5 * _GB)) / per_sec
        cap_sec = max(cap_sec, 60.0)
    try:
        _forced = float(os.environ.get("ASMR_SEP_BATCH_SEC", "0"))
        if _forced > 0:
            cap_sec = _forced if cap_sec <= 0 else min(cap_sec, _forced)
    except ValueError:
        pass
    total_speech = sum(e - a for a, e in segs)
    if cap_sec <= 0 or total_speech <= cap_sec:
        return [segs]
    batches, cur, cur_len = [], [], 0.0
    for s, e in segs:
        L = e - s
        overlap = bool(cur) and s < cur[-1][1]
        if cur and not overlap and cur_len + L > cap_sec:
            batches.append(cur)
            cur, cur_len = [], 0.0
        cur.append((s, e))
        cur_len += L
    if cur:
        batches.append(cur)
    return batches

def expand_with_sr(vocals, segs, lens, sr, total_len, ch):
    out = np.zeros((total_len, ch), dtype="float32")
    pos = 0
    for (s, e), n in zip(segs, lens):
        if n <= 0:
            continue
        a = int(s * sr)
        b = min(a + n, total_len)
        n2 = min(b - a, len(vocals) - pos)
        if n2 <= 0:
            break
        chunk = vocals[pos:pos + n2]
        if chunk.shape[1] != ch:
            if chunk.shape[1] == 1:
                chunk = np.repeat(chunk, ch, axis=1)
            else:
                chunk = chunk[:, :ch]
        out[a:a + n2] = chunk
        pos += n2
    return out


# ══════════════════════════════════════════════════════════
# P3：块间并行分离（ASMR_SEP_PARALLEL，默认 2=自动过闸并行；设 1 强制串行）
# ══════════════════════════════════════════════════════════
# 设计要点（详见 P3_人声分离并行_实现报告.md）：
#   · audio_separator 的 Separator / 模型实例带可变状态（per-call 的
#     audio_file_path、输出路径、clear_file_specific_paths 等），
#     **不能跨线程共享** —— 每个 worker 用【独立实例】，不是加锁。
#     加锁会让分离重新串行，等于没并行。
#   · 并行只改「分离」这一步的调度；写盘仍走 write_vocals_batches，
#     且按【批号升序】把结果装回 batch_args —— 顺序/拼接/写盘与串行逐字节一致。
#   · 显存/提交内存不够时自动退回串行；异常向上抛给单文件处理（记为失败）。
_PARA_EXTRA_SEPS = []   # 额外 worker 的 Separator（不含主实例），跨文件复用


class _SepCancelled(Exception):
    """并行任务被取消（用户中断 / 其它批已失败）。"""
    pass


def _gpu_free_bytes():
    """当前 CUDA 设备空闲显存（字节）；不可用返回 None。"""
    try:
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            return int(free)
    except Exception:
        pass
    return None


def _is_oom(exc):
    """异常是否为『显存/内存不足』（用于自动退回串行）。"""
    try:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg or "not enough memory" in msg
            or "defaultcpuallocator" in msg or "cannot allocate memory" in msg)


def _parallel_workers_for(batches):
    """决定本文件用几个 worker 并行（返回 1 = 串行）。

    ASMR_SEP_PARALLEL：默认 2=自动（过显存/内存闸才并行，否则串行）；设 1 强制串行。
    只有批数 >=2 才有意义。并行前先过两道资源闸，任一不过就退回串行：
      ① 显存：主模型已加载，再放 (want-1) 份模型够不够；
      ② 提交内存：并行时同时活着 want 批，宿主提交额度要能容纳。
    """
    try:
        want = int(os.environ.get("ASMR_SEP_PARALLEL", "2"))
    except (TypeError, ValueError):
        want = 1
    if want < 2 or len(batches) < 2:
        return 1
    want = min(want, len(batches), 4)
    try:
        _max_speech = max(sum(e - a for a, e in b) for b in batches)
    except Exception:
        _max_speech = 0.0
    # ① 显存闸：每份额外模型按 2.7 GB 保守估（权重 + 激活余量）
    free = _gpu_free_bytes()
    if free is None:
        print("  [并行] 检测不到 CUDA 显存（核显/无独显），保守退回串行")
        return 1
    _need_gpu = int(2.7 * _GB) * (want - 1) + int(0.5 * _GB)
    if free < _need_gpu:
        print(f"  [并行] 显存不足：空闲 {free / _GB:.1f} GB < 需 {_need_gpu / _GB:.1f} GB，退回串行")
        return 1
    # ② 提交内存闸：want 批同时在内存
    try:
        _phys, _commit = _memory_status()
        _avail = _commit or _phys
        if _avail and _max_speech > 0:
            _per_batch = int(_max_speech * 2.2 * 1024 * 1024 + 0.5 * _GB)
            _need_host = _per_batch * want + int(0.5 * _GB)
            if _avail < _need_host:
                print(f"  [并行] 可用提交内存不足：{_avail / _GB:.1f} GB < 需 {_need_host / _GB:.1f} GB，退回串行")
                return 1
    except Exception:
        pass
    return want


def _get_extra_separator(i):
    """取第 i 个额外 worker 的 Separator（延迟创建，未加载模型）。"""
    while len(_PARA_EXTRA_SEPS) <= i:
        _PARA_EXTRA_SEPS.append(build_separator())
    return _PARA_EXTRA_SEPS[i]


def _drop_extra_separators():
    """清掉额外的 Separator 实例并释放显存（退回串行 / 出错时用）。"""
    global _PARA_EXTRA_SEPS
    _PARA_EXTRA_SEPS = []
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _make_parallel_separate_fn(n_workers):
    """构造并行用的 separate 可调用对象。

    内部维护 n_workers 个【互不共享】的 Separator（主实例 + 额外实例）。
    每个 worker 同一时刻只借用一个实例（queue 收发），保证同一实例永不
    被两个线程同时调用 —— 这是 audio_separator 非线程安全下的正确用法。
    额外实例延迟到首次使用时 load_model；显存不够会在 worker 线程里抛
    OOM，由上层捕获后退回串行。
    """
    import queue as _queue
    pool = _queue.Queue()
    pool.put(separator)                       # 主实例（已加载）
    for _i in range(1, n_workers):
        pool.put(_get_extra_separator(_i - 1))
    _model_file = config["model"]["sep"]

    def _fn(path):
        sep = pool.get()
        try:
            if getattr(sep, "model_instance", None) is None:
                with Heartbeat("加载并行 worker 模型"):
                    sep.load_model(model_filename=_model_file)
            return sep.separate(path)
        finally:
            pool.put(sep)

    return _fn


def _run_parallel_batch_separation(jobs, separate_fn, n_workers, cancel_event=None):
    """并行分离相邻批，按【批号】取回结果。

    jobs        : [(bi, btmp_or_None), ...]，btmp 为 None 的批跳过分离
    separate_fn : path -> voc_files，由 _make_parallel_separate_fn 提供
    返回          : {bi: voc_files | None}；任一批抛异常则取消其余并抛出
                    （异常正确传播给调用方）。

    不保证完成顺序，但结果以 bi 为键、由调用方按 bi 升序取用 —— 因此
    并行不改变输出顺序/拼接位置。
    """
    import threading as _th
    from concurrent.futures import ThreadPoolExecutor

    results = {}
    todo = []
    for bi, btmp in jobs:
        if btmp is None:
            results[bi] = None
        else:
            todo.append((bi, btmp))
    if not todo:
        return results

    cancel_event = cancel_event or _th.Event()
    _n = max(1, int(n_workers))
    ex = ThreadPoolExecutor(max_workers=_n, thread_name_prefix="sep-p3")
    futures = {}

    def _task(path):
        if cancel_event.is_set():
            raise _SepCancelled("canceled")
        return separate_fn(path)

    try:
        for bi, btmp in todo:
            futures[ex.submit(_task, btmp)] = bi
        # 按提交顺序（=批号升序）回收；executor 内部并行执行
        for fut in list(futures):
            results[futures[fut]] = fut.result()
    except BaseException:
        cancel_event.set()
        for f in futures:
            f.cancel()
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)
    return results


def _read_batch_chunks(flac, sr, total_len, bsegs):
    """按批局部读原音频，返回 (blens, bchunks)。与旧多批循环逐条一致。"""
    blens, bchunks = [], []
    for s, e in bsegs:
        a = int(s * sr)
        b2 = min(int(e * sr), total_len)
        if b2 <= a:
            blens.append(0)
            continue
        ch_, _sr2 = sf.read(flac, start=a, stop=b2, dtype="float32", always_2d=True)
        blens.append(len(ch_))
        bchunks.append(ch_)
    return blens, bchunks


def _collect_batch_output(voc_files, base, bi, tmp_files):
    """从一次 separate() 的返回里取人声，复制成确定命名 _voc_{base}_b{bi}.wav。

    返回 (vdst, ok)。逻辑与旧多批循环完全一致（含临时文件登记、Instrumental 清理）。
    """
    voc = [f for f in (voc_files or []) if "Vocals" in str(f)]
    if not voc:
        return None, False
    vt = voc[0]
    voc_path = vt if os.path.isabs(vt) else os.path.join(tempfile.gettempdir(), vt)
    vdst = os.path.join(tempfile.gettempdir(), f"_voc_{base}_b{bi}.wav")
    _shutil_disk.copyfile(voc_path, vdst)
    tmp_files.append(voc_path)
    if os.path.isfile(voc_path):
        tmp_files.append(vdst)
    for f in (voc_files or []):
        if "Instrumental" in str(f):
            it = f if os.path.isabs(f) else os.path.join(tempfile.gettempdir(), f)
            if os.path.isfile(it):
                tmp_files.append(it)
    return vdst, True


# ══════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════
extensions = (".flac", ".wav", ".mp3")
pattern = os.path.join(config["path"]["pre"], "*.*")
audio_files = [f for f in sorted(glob.glob(pattern)) if f.lower().endswith(extensions)]

if not audio_files:
    print(f"在 {config['path']['pre']} 中没有找到音频文件")
    sys.exit(1)

print(f"待分离: {len(audio_files)} 个文件")
print(f"正在加载模型: {config['model']['sep']}")

def build_separator():
    """构造并返回一个【尚未 load_model】的 Separator 实例。

    参数与原单实例完全一致。P3 并行模式给每个 worker 各造一个独立实例：
    audio_separator 的 Separator / 模型实例带可变状态（per-call 的音频路径、
    输出路径、clear_file_specific_paths 等），跨线程共享会互相踩坏，
    所以只能「每 worker 独立实例」，不能用共享实例加锁（加锁等于串行）。
    """
    return Separator(
        model_file_dir=config["path"]["model"],
        # ★ 输出到临时目录，不能直接写 1audio。
        #   原来写 1audio 时，分离拼接音频产生的 concat_xxx_(Instrumental)/(Vocals)
        #   也会落在 1audio 里 —— 实测跑一个文件就多出 2 个 6.6 MB 的垃圾文件，
        #   下游第 4 步会把 Instrumental 也当成人声处理。
        #   真正要保留的只有下面填回原长度后写的那一个。
        output_dir=tempfile.gettempdir(),
        output_format="wav",
        use_autocast=True,
        # ★ 2026-11-28 提速：原来这里的 vr_params 是**死参数** —— audio_separator
        #   按 model_type 选 arch_specific_params（separator.py:242、:914），
        #   BS-RoFormer 的 model_type 是 MDXC，只读 mdxc_params，vr_params 一个字段都不看。
        #   实测证据：把 vr_params 的 overlap 4->2、shifts 2->1、batch 1->4 之后，
        #   同一素材分离耗时 29 秒 -> 29 秒，一秒没变。
        #   真正生效的是 mdxc_params（默认 segment_size 256 / overlap 8 / batch 1）。
        vr_params={
            "batch_size": 1,
            "window_size": 512,
            "enable_autocast": True,
            "overlap": 8,
            "pitch_shift": 0,
            "shifts": 2,
        },
        # ★ 实测结论（2026-11-28）：mdxc 的 overlap 不是「重叠倍数」，是「步长秒数」——
        #   mdxc_separator.py:305  desired_step = int(self.overlap * sample_rate)，:306 step = min(desired_step, chunk_size)。
        #   chunk_size = 441 x (dim_t-1) = 8.0 秒，所以 overlap=8 时 step 恰好等于 chunk_size（不重叠）。
        #   overlap 写 4 会让 step 变 4 秒、forward 次数翻倍（实测 45 秒 vs 29 秒）。
        #   要更快只能减小 step 之外的量（换模型/降采样），参数层面已经到顶。
        #   batch_size 对 RoFormer 无效（mdxc_separator.py:273 库作者原话：not utilized）。
        #
        # ★★ v1.40.9 修一个**短音频必崩**的 bug：segment_size 256 → 801。
        #
        #   崩溃现象（用户 m28070 截图 + `_运行日志.txt` 实证）：
        #     hhd800.com@FC2-PPV-4679178_3   VAD 只圈出 2.3 秒（占 1.4%）
        #     ERROR - Failed to process file: The size of tensor a (0) must
        #             match the size of tensor b (100107) at non-singleton dimension 2
        #
        #   机理（读 audio_separator 源码推出来的）：
        #     · 模型 yaml 的 inference.dim_t = 801（这是正常的推理窗口）
        #     · 我们一直传 segment_size=256
        #     · mdxc_separator.py:138 对 **< 10 秒**的音频自动把
        #       override_model_segment_size 置 True（日志里那行
        #       "Audio duration (2.28s) is less than 10 seconds" 就是它）
        #     · 置 True 后 :278 改用 self.segment_size（= 我们传的 256），
        #       而 :281 的正常分支用的是 model_data_cfgdict.inference.dim_t（= 801）
        #     · chunk_size = stft_hop(441) × (segment_size-1)
        #           256 → 112,455 采样 ≈ 2.55 秒
        #           801 → 352,800 采样 ≈ 8.00 秒
        #     · 音频 2.28 秒 < chunk 2.55 秒 → 排不满一个 chunk →
        #       STFT 分块后某一维算出 0 → 正是 "tensor a (0)"。
        #
        #   也就是说：**短音频本来走的是「不该 override」的正常分支**，
        #   结果一 override 反而把窗口从 8 秒砍到 2.55 秒，把原本能跑的长音频
        #   窗口变成了「比音频还长」，必崩。
        #   改成 801 与模型默认一致，override 就变成无操作，短音频也按 8 秒窗口处理
        #   （内部会 padding），不再崩。
        #
        #   验证方式：拿 hhd800.com@FC2-PPV-4679178_3（VAD 2.3 秒）重跑，
        #   应能正常产出人声，而不是 tensor a (0)。
        mdxc_params={
            "segment_size": 801,
            "override_model_segment_size": False,
            "batch_size": 1,
            "overlap": 8,
            "pitch_shift": 0,
        },
    )

separator = build_separator()

with Heartbeat(f"加载模型 {config['model']['sep']}"):
    separator.load_model(model_filename=config["model"]["sep"])

print("开始批量处理 ...")

_ok = []
_fail = []
_skip = []  # VAD 0 段：纯 BGM / 全静音，没人声可分离
_tmp_files = []

emit("stage", "start", 3)

# ★ v1.30.9：第 3 步（人声分离）也上报运行时状态。
#
#   BS-Roformer 是整条流水线里最慢的一步（几分钟到十几分钟），
#   原来这一步只发 stage/file，界面「当前动作」一直是空的，
#   用户完全看不出它是卡住了还是在跑。
#
#   separate() 是同步阻塞调用，只能在后台线程里定时采样。
try:
    from status_probe import StatusProbe as _StatusProbe3
    _probe3 = _StatusProbe3(0, config["device"], os.getpid())
    _STAT3 = True
except Exception:
    _probe3 = None
    _STAT3 = False

if _STAT3:
    try:
        _s3 = _probe3.poll()
        if _s3:
            emit("stat", _s3)
    except Exception:
        pass

    import threading as _st_th3
    _st_stop3 = _st_th3.Event()

    def _st_loop3():
        while not _st_stop3.wait(3.0):
            try:
                _s = _probe3.poll()
                if _s:
                    emit("stat", _s)
            except Exception:
                pass

    _st_th3.Thread(target=_st_loop3, daemon=True).start()
_total = len(audio_files)
_pj("b", 0, _total, "开始", force=True)
for _idx, flac in enumerate(audio_files, 1):
    emit("file", _idx, _total, os.path.basename(flac))
    _pj("b", _idx - 1, _total, os.path.basename(flac))
    base = os.path.splitext(os.path.basename(flac))[0]
    print(f"\n处理: {os.path.basename(flac)}")

    segs = load_vad_segments(flac)
    if segs is None:
        print("  [退回] 没有 VAD 段信息，整段分离")
        with Heartbeat(f"人声分离 {base}"):
            try:
                out = separator.separate(flac)
                # ★ 整段分离的输出在【临时目录】（见上面 output_dir 的注释），
                #   必须自己搬进 1audio。原来这里直接 _ok.append 就 continue，
                #   结果 1audio 一个文件都没有 —— 下面的产出检查会报
                #   「人声分离没有产出任何文件」，退出码 1，整批中止。
                #   实测踩过：第3步跑了 49 分钟后失败。
                outs = out if isinstance(out, (list, tuple)) else [out]
                voc = [str(f) for f in outs
                       if "Vocals" in os.path.basename(str(f))]
                if not voc:
                    raise RuntimeError("分离没有产出 Vocals 文件")
                voc_path = voc[0] if os.path.isabs(voc[0]) else os.path.join(
                    tempfile.gettempdir(), voc[0])
                if not os.path.isfile(voc_path):
                    raise RuntimeError(f"找不到分离结果: {voc_path}")
                stem = os.path.splitext(os.path.basename(flac))[0]
                dst = os.path.join(
                    config["path"]["audio"],
                    f"{stem}_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav")
                _shutil_disk.copyfile(voc_path, dst)
                _tmp_files.append(voc_path)
                _ok.append(base)
                print(f"  整段分离完成（已放入 1audio）: {os.path.basename(dst)}")
            except Exception as e:
                print(f"  [失败] {type(e).__name__}: {e}")
                _fail.append((base, str(e)[:120]))
        continue

    if not segs:
        # VAD 文件存在但 0 段语音：赠送的 BGM / 全静音，本来就没有人声。
        # 直接跳过，千万别退回整段分离 —— 那会白跑几十分钟再产出一条静音轨。
        print("  [跳过] VAD 0 段：没有人声（赠送的 BGM / 纯静音），无需分离")
        _skip.append(base)
        continue

    total_sec = sum(b - a for a, b in segs)
    # ★ v1.22.2：有效语音太短时不要送进分离模型。
    #   BS-RoFormer 处理 1~2 秒的短音频会崩：
    #   "The size of tensor a (0) must match the size of tensor b (76293)"。
    #   阈值取 2.0 秒（实测 1.74 秒必崩；2 秒以上一般能跑）。
    #
    # ★ v1.40.9：阈值 2.0 → 4.0。实测 2.0 不够 —— 「2 秒以上一般能跑」
    #   这句话被现实推翻过：
    #     `hhd800.com@FC2-PPV-4679178_3` VAD 只圈出 **2.3 秒**（占 1.4%），
    #     刚好越过 2.0 的阈值被放行，模型照样崩：
    #       The size of tensor a (0) must match the size of tensor b (100107)
    #     mdxc_separator 在音频 < 10 秒时会自动打开
    #     override_model_segment_size（日志里那行 WARNING 就是它），
    #     于是 segment_size 被改成整段长度，dim_t 变成一个和 2.3 秒对不上的
    #     数 —— 2~4 秒这个区间恰好落在「自动 override 之后仍然对不齐」的
    #     窗口里，必崩。
    #   实测历史日志里 VAD 语音 < 5 秒的一共两例：2.3s 崩、3.1s 侥幸成功。
    #   4.0 秒是「模型稳定能跑」的下限，同时不影响任何正常文件
    #   （日志里其余全部 ≥ 41 秒，占比 99%）。
    MIN_SPEECH_SEC = 4.0
    if total_sec < MIN_SPEECH_SEC:
        print(f"  [跳过] 有效语音只有 {total_sec:.1f}s（< {MIN_SPEECH_SEC:.0f}s），"
              f"不送分离模型（短音频会崩），继续下一个")
        _skip.append(base)
        continue
    try:
        # ── 读原音频信息（不整段载入）──────────────────────────
        # ★ v1.30.2：原来 read_audio 一次性读整段（2 小时 48k 立体声
        #   float32 ≈ 1.3 GB 提交内存），但真正用到的只有 VAD 圈出的
        #   15%~40%。改成只读 header，拼接时用 sf.read(start,stop)
        #   局部读。配合下面「流式填回」，分离阶段的内存峰值不再
        #   随文件总长增长（实测 33 分钟素材：净增 7.07 → 约 6 GB，
        #   2 小时素材从 14 GB 降到 6 GB 出头）。
        _ainfo = sf.info(flac)
        sr = _ainfo.samplerate
        total_len = _ainfo.frames
        n_ch = _ainfo.channels
        dur = total_len / sr
        print(f"  VAD: {len(segs)} 段 / {total_sec:.1f}s（占 {total_sec / dur * 100:.1f}%）")

        # ── v1.27.2：分离前先查可用内存 ────────────────────────
        # ★ v1.27.4：按「提交内存」判定，不再按物理内存。
        #   Windows 上 malloc 失败几乎都是提交额度到顶，物理不足只换页。
        # ★ v1.30.2：流式化之后内存不再随【文件总长】增长，只随【语音总长】：
        #     5.5 GB 固定（模型 + CUDA 上下文）+ 语音秒数 × 2.2 MB/s
        #   （同机实测：语音 56.5s 净增 5.70 GB，语音 534.5s 净增 6.76 GB）
        #   额度不够整跑时，plan_batches 会按额度分批 —— 每批峰值只和
        #   该批语音长有关。只有连【一批最小 60 秒】都放不下时才报错跳过。
        _phys, _commit = _memory_status()
        # 只看提交额度。物理不足 → 系统换页（只是慢）；提交不足 → 直接 malloc 失败。
        _avail = _commit or _phys
        _batches = plan_batches(segs, _avail)
        _max_batch = max(sum(e - a for a, e in b) for b in _batches)
        if _avail:
            # 基线已付，这里只算单批增量 + 安全余量
            _need = int(_max_batch * 2.2 * 1024 * 1024 + 0.5 * _GB)
            if _avail < _need:
                print(f"  [失败] 内存不足：需要约 {_need / _GB:.1f} GB 提交额度，"
                      f"当前只能再拿到 {_avail / _GB:.1f} GB")
                print(f"        （{dur / 60:.0f} 分钟音频、其中语音 {total_sec / 60:.1f} 分钟，"
                      f"已按额度切成 {len(_batches)} 批仍放不下）")
                if _commit and _commit < _need:
                    print("        拦你的是「提交内存」而不是物理内存 ——")
                    print("        多半是虚拟内存（页文件）设得太小或被关闭了。")
                    print("        修法：此电脑→属性→高级系统设置→性能设置→高级→"
                          "虚拟内存→改成「系统管理的大小」或手工 32768 MB，重启后再试。")
                print("        也可以改用兼容模式（不需要人声分离，内存需求约 2~3 GB）")
                _fail.append((base, f"内存不足（需 {_need / _GB:.1f} GB，"
                                    f"有 {_avail / _GB:.1f} GB）"))
                continue

        stem = os.path.splitext(os.path.basename(flac))[0]
        dst = os.path.join(config["path"]["audio"],
                           f"{stem}_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav")

        if len(_batches) == 1:
            # ── 单批：行为与旧版一致 ──
            # ★ merged 数组在闸【之后】才分配：闸不过的文件不该再为它
            #   冒 OOM 风险（语音 2 小时 = 1.7 GB float32）。
            merged, lens = concat_by_segments_partial(flac, sr, segs, total_len)
            if merged is None or len(merged) == 0:
                print("  [跳过] 没有可拼接的语音段")
                _fail.append((base, "VAD 段全为空"))
                continue
            tmp = os.path.join(tempfile.gettempdir(), f"_concat_{base}.flac")
            write_flac(tmp, merged, sr)
            _tmp_files.append(tmp)
            del merged
            print(f"  拼接: {sum(lens) / sr:.1f}s → {os.path.basename(tmp)}")

            with Heartbeat(f"人声分离 {base}"):
                voc_files = separator.separate(tmp)

            voc = [f for f in voc_files if "Vocals" in f]
            if not voc:
                # ★ v1.27.2：走到这里不是「短音频」—— 真正短的在上游
                #   total_sec < MIN_SPEECH_SEC 就被拦掉了。返回空列表只可能是
                #   模型内部失败，最常见的是内存不足。必须记为失败，否则
                #   _fail 为空 → 退出码 0 → 界面显示「完成」但没有任何字幕。
                print("  [失败] 分离没有产出人声（常见原因：内存不足或模型加载失败）")
                _fail.append((base, "分离未产出人声（可能内存不足）"))
                continue
            vt = voc[0]
            voc_path = vt if os.path.isabs(vt) else os.path.join(tempfile.gettempdir(), vt)
            if os.path.isfile(voc_path):
                _tmp_files.append(voc_path)
            # Instrumental 也一并删掉（我们只要人声）
            for f in voc_files:
                if "Instrumental" in f:
                    it = f if os.path.isabs(f) else os.path.join(tempfile.gettempdir(), f)
                    if os.path.isfile(it):
                        _tmp_files.append(it)

            _vi = sf.info(voc_path)
            print(f"  人声: {_vi.frames / _vi.samplerate:.1f}s")
            write_vocals_expanded(dst, segs, lens, sr, total_len, n_ch, voc_path)
        else:
            # ── 多批：拼接文件按批写，批批分离，流式填回 ──
            # P3：块间并行（ASMR_SEP_PARALLEL，默认 1=串行，行为完全不变）。
            print(f"  内存不足整跑，按额度分 {len(_batches)} 批分离"
                  f"（每批语音约 {sum(e - a for a, e in _batches[0]):.0f}s）")
            # ① 串行准备每批输入 flac（一次只持一批 bmerged，内存与串行一致）
            prep = []   # [(bsegs, blens, btmp_or_None), ...] 严格按批顺序
            for bi, bsegs in enumerate(_batches):
                blens, bchunks = _read_batch_chunks(flac, sr, total_len, bsegs)
                if not bchunks:
                    prep.append((bsegs, blens, None))
                    continue
                bmerged = np.concatenate(bchunks, axis=0)
                del bchunks
                btmp = os.path.join(tempfile.gettempdir(), f"_concat_{base}_b{bi}.flac")
                write_flac(btmp, bmerged, sr)
                _tmp_files.append(btmp)
                del bmerged
                prep.append((bsegs, blens, btmp))
            # ② 分离：并行（>=2 worker）或串行，结果按批号取回
            _n_workers = _parallel_workers_for(_batches)
            _sep_results = None
            if _n_workers >= 2:
                jobs = [(i, p[2]) for i, p in enumerate(prep)]
                try:
                    with Heartbeat(f"人声分离 {base}（并行 {_n_workers} worker）"):
                        _sep_results = _run_parallel_batch_separation(
                            jobs, _make_parallel_separate_fn(_n_workers), _n_workers)
                    print(f"  [并行] {_n_workers} 个 worker 分离完成（结果按批号顺序装回）")
                except Exception as _pe:
                    if _is_oom(_pe):
                        print(f"  [并行] 运行中显存/内存不足"
                              f"（{type(_pe).__name__}: {str(_pe)[:100]}），本文件退回串行")
                        _drop_extra_separators()
                        _sep_results = None
                    else:
                        raise
            # ③ 按批号顺序装回 batch_args（串/并行共用这段，保证顺序一致）
            batch_args = []
            ok_all = True
            for bi, (bsegs_, blens_, btmp_) in enumerate(prep):
                if btmp_ is None:
                    batch_args.append((bsegs_, blens_, None))
                    continue
                if _sep_results is not None:
                    voc_files = _sep_results.get(bi)
                else:
                    with Heartbeat(f"人声分离 {base}（批 {bi + 1}/{len(prep)}）"):
                        voc_files = separator.separate(btmp_)
                vdst, ok = _collect_batch_output(voc_files, base, bi, _tmp_files)
                if not ok:
                    print(f"  [失败] 批 {bi + 1}/{len(prep)} 没有产出人声"
                          f"（常见原因：内存不足）")
                    ok_all = False
                    break
                batch_args.append((bsegs_, blens_, vdst))
            if not ok_all:
                _fail.append((base, "分批分离未产出人声（可能内存不足）"))
                continue
            write_vocals_batches(dst, [x for x in batch_args if x[2] is not None],
                                 sr, total_len, n_ch)
            _vi_total = sum(sf.info(x[2]).frames for x in batch_args if x[2])
            print(f"  人声: {_vi_total / sr:.1f}s（{len(batch_args)} 批）")

        print(f"  填回原长度: {total_len / sr:.1f}s → {os.path.basename(dst)}")
        _ok.append(base)
    except Exception as e:
        # 单个文件分离异常（模型限制/文件损坏）→ 记为失败，但不中止整批。
        # 只有「整批一个都没产出 且 存在失败」时才让退出码变 1（文件末尾判断）。
        print(f"  [失败] 分离异常（{type(e).__name__}: {e}），继续下一个")
        _fail.append((base, f"{type(e).__name__}: {str(e)[:120]}"))

# 清理临时文件
for t in _tmp_files:
    try:
        os.remove(t)
    except Exception:
        pass

try:
    if _STAT3:
        _st_stop3.set()
except Exception:
    pass
emit("stage", "done", 3)
_pj("b", _total, _total, "全部完成", force=True)
print("\n" + "=" * 60)
print(f"人声分离完成：成功 {len(_ok)} 个，失败 {len(_fail)} 个，"
      f"跳过 {len(_skip)} 个（无语音）")
if _fail:
    for b, why in _fail:
        print(f"  ✗ {b}: {why}")
print("=" * 60)

# 产出检查
_produced = [f for f in os.listdir(config["path"]["audio"])
             if f.lower().endswith((".wav", ".flac", ".mp3"))]
if not _produced:
    if _fail:
        # 整批一个都没产出，而且有真错误（磁盘满/模型崩/文件损坏）
        # → 这才是需要中止的情况，让用户看到。
        print("[失败] 人声分离没有产出任何文件，且存在处理错误：")
        for b, why in _fail:
            print(f"  ✗ {b}: {why}")
        sys.exit(1)
    # 全部是「无语音/短音频」跳过 → 正常结束，流水线继续
    print(f"[跳过] 本批没有可分离的人声（跳过 {len(_skip)} 个），流水线继续")
    sys.exit(0)
print(f"产出 {len(_produced)} 个文件")
