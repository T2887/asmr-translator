# ─────────────────────────────────────────────────────────────
# 【必须在任何第三方 CUDA 库之前执行】
#
# 让 ONNX Runtime / CTranslate2 能找到 cuDNN 和 cuBLAS。
#
# 背景：onnxruntime-gpu 的 CUDA provider 在加载时会去 LoadLibrary
#   "cudnn64_9.dll" 这类文件。这些 DLL 其实随 PyTorch 一起装在了
#   env\Lib\site-packages\torch\lib 下，但【那个目录不在系统 PATH 里】。
#   结果：provider 加载失败 → ONNX Runtime 只打一行 warning 就
#   【静默回退 CPU】→ 程序照常跑完，只是慢几十倍。
#   实测现象：BS-Roformer 人声分离在 5070 上跑了 7 分钟还没完，
#   而 GPU 利用率只有 8%。
#
#   PyTorch 自己不受影响（它内部知道自己的 DLL 在哪），
#   倒霉的只有那些"借用"CUDA 的第三方运行时。
#
#   add_dll_directory 必须在 import 这些库之前调 —— 它们是在
#   import 那一刻就去加载 provider DLL 的，之后再补就晚了。
#   这里用 sys.executable 推出路径，避免提前 import torch
#   （import torch 本身也会锁住 DLL 搜索路径）。
# ─────────────────────────────────────────────────────────────
import os as _dll_os
import sys as _dll_sys
import pathlib as _dll_pl

try:
    # 注意是 .parent 而不是 .parent.parent：
    #   env\python.exe  ->  .parent = env\      （site-packages 就在 env\Lib 下）
    #   写多一层会得到项目根目录，那个路径下没有 Lib，判断为 False 就静默跳过了。
    _env_root = _dll_pl.Path(_dll_sys.executable).parent
    _torch_lib = _env_root / "Lib" / "site-packages" / "torch" / "lib"
    if _torch_lib.is_dir():
        _dll_os.add_dll_directory(str(_torch_lib))
        _dll_os.environ["PATH"] = str(_torch_lib) + _dll_os.pathsep + _dll_os.environ.get("PATH", "")
except Exception:
    pass

import os
import sys
import glob
from pathlib import Path
from srt_util import read_srt, write_srt
# ★ v1.30.3：运行时状态采集（按设备显示 GPU 或 CPU 指标）。
#   和兼容模式共用同一套采集器，避免两套实现漂移。
try:
    from status_probe import StatusProbe as _StatusProbe
    _STATUS_OK = True
except Exception:
    _StatusProbe = None
    _STATUS_OK = False
import time
import faster_whisper.vad
import faster_whisper.transcribe
from unittest.mock import patch
from faster_whisper import WhisperModel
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


# ★ P2（全量/精简模式词级打轴）：用 whisper segment.words 的真实词时间切短语级字幕。
#   ASMR_WORD_SPLIT=0 可完全关闭（回退整段一行 + whisper_split 按字数比例拆）。
_WORD_SPLIT = os.environ.get("ASMR_WORD_SPLIT", "1").strip() != "0"


def _seg_words(seg):
    """取 faster-whisper segment 的词级时间 [(word_text, start, end), ...]。"""
    ws = getattr(seg, "words", None) or []
    out = []
    for w in ws:
        wt = getattr(w, "word", "") or ""
        t0 = getattr(w, "start", None)
        t1 = getattr(w, "end", None)
        if not wt or t0 is None or t1 is None:
            continue
        out.append((wt, float(t0), float(t1)))
    return out


def _word_split_rows(words, seg_a, seg_b, max_chars=16, max_dur=5.0, hard=24, hard_len=30):
    """按真实词时间把一段 whisper segment 切成短语级行 [(start,end,text), ...]。

    切点优先级：句末标点 > 到达字数/时长上限 > 词间停顿(>=0.35s)。
    文本 = 命中词的 word 原样拼接，保证不丢字、不改写。
    """
    import re as _rwre
    _punct = _rwre.compile(r"[。！？!?…、，,；;：:）)」』】]$")
    _cjk = _rwre.compile(r"[\u4e00-\u9fff]")
    rows = []
    cur = []
    cur_chars = 0
    cs = None
    for i, (w, t0, t1) in enumerate(words):
        if cs is None:
            cs = t0
        cur.append((w, t0, t1))
        cur_chars += len(_cjk.findall(w))
        gap = (words[i + 1][1] - t1) if i + 1 < len(words) else 0.0
        end_p = bool(_punct.search(w))
        _cur_len = sum(len(x[0]) for x in cur)
        if (end_p and cur_chars >= 4) or cur_chars >= max_chars \
                or (t1 - cs) >= max_dur or gap >= 0.35 or cur_chars >= hard \
                or _cur_len >= hard_len:
            t = "".join(x[0] for x in cur).strip()
            if t:
                rows.append((cs, cur[-1][2], t))
            cur = []
            cur_chars = 0
            cs = None
    if cur:
        t = "".join(x[0] for x in cur).strip()
        if t:
            rows.append((cs, cur[-1][2], t))
    out = []
    for (a, b, t) in rows:
        a = max(a, seg_a)
        b = min(b, seg_b)
        if b <= a:
            b = a + 0.01
        out.append((round(a, 2), round(b, 2), t))
    for i in range(1, len(out)):
        if out[i][0] < out[i - 1][1]:
            pa, pb, pt = out[i - 1]
            if out[i][0] > pa:
                out[i - 1] = (pa, out[i][0], pt)
    if max_dur and max_dur > 0:
        _c = []
        for (a, b, t) in out:
            if b - a > max_dur:
                b = round(a + max_dur, 2)
            _c.append((a, b, t))
        out = _c
    return out


# ─────────────────────────────────────────────────────────────
# 领域提示 + 热词（v1.17.1）
#
# 目的：把「专有词、语气词、高频表达」提前告诉解码器，减少
#   把「秘书」译成「卑处」这类固定错译，也让口语更自然。
#
# 为什么 hotwords 用【中文】而不是日文：
#   这个模型是 task="translate"（日→中一步出中文）。hotwords 是
#   作为 prompt 注入的，用中文能直接引导解码器输出正确的中文词；
#   塞日文词反而可能让模型在日文 token 和中文输出之间打架
#   （实测建议来自千问的 review）。
#
# 为什么不开 no_repeat_ngram_size=3：
#   它禁止同一段解码里出现重复 3-gram，会把「去了 去了 去了」这种
#   【真实重复喊叫】也压掉；而本项目 8% 的相邻重复大多发生在
#   【不同 segment 之间】，这个参数根本管不到。要压跨段重复应该动
#   condition_on_previous_text（那是另一个 A/B，不在本次范围）。
#
# 想调就改这两行，改完建议用同一段素材对比，别只看单条。
# ─────────────────────────────────────────────────────────────
# ★ v1.30.8：把 prompt 砍短 —— 长 prompt 会「变成一条字幕」。
#
#   实测（04 号素材 140~260s，同参数只换 prompt）：
#     · 旧 prompt（下面注释里那条）：
#         140.0-147.0  以下是日语成人向音声的中文翻译化 句子短促语用肉棒 舒服 去了？保留
#       140~147 秒这段音频里只有接吻声，whisper 没人声可译，就把 prompt
#       本身当正文吐了出来 —— 这就是 v1.30.3 要加 _LEAK_KEYS 拦的那个泄漏。
#     · 换成这条短的：同样位置变成「亲亲」，不再回显 prompt。
#
#   另外，旧 prompt 里那串术语（肉棒、小穴、舒服、去了）正是幻觉台词的
#   词汇来源：接吻段被编成「让你尽情地射精 让你尽情地高潮」这种话，
#   用的全是 prompt 给的词。术语本来就该由 fixes.txt / terms_fix 在
#   整理阶段修，不该塞进 whisper 的上下文里当燃料。
#
#   旧值留档（要回滚直接换回来）：
#     "以下是日语成人向音声的中文翻译，口语化、句子短促，术语用肉棒、小穴、舒服、去了，保留语气词。"
_INITIAL_PROMPT = "口语化的中文翻译，句子短促，保留语气词。"
# ★ v1.29：从全局热词里移除「秘书」「社长」这两个【角色词】。
#
#   这两个词原本是为了某个特定作品加的（那个作品里有「社长」角色），
#   放在全局 _HOTWORDS 里会污染所有其它作品 —— 实测 04 号文件
#   （「ゆりか/由梨香」的个人音声）里，「社长」出现了至少 12 次：
#     「对不起 社长」「真是的 社长」「最喜欢社长了」……
#   用户明确反馈这不是该作品的称呼。
#
#   热词是作为 prompt 注入的，模型会顺着它把相近的称呼都往「社长」上靠
#   （原文多半是「お客様＝客人先生」或某个角色名）。
#
#   角色词/人名这类作品级词汇应该放 hotwords_<stem>.txt，只在对应作品生效
#   （见 _load_extra_hotwords）。全局只保留【通用的性行为术语】。
# ★ v1.30.3：从 25793 对官方字幕语料里挖掘出的【通用术语】并入全局热词。
#
#   挖掘口径（学的是「要能通用」，不是堆词）：
#     · 必须跨 ≥2 个不同作品稳定出现（各作品内 ≥2 次）→ 排除作品专属称呼
#     · 必须是完整词形（2~4 字），排除短语/切分碎词/带方位词的
#     · 排除语法虚词（那么/好了/不过）——它们本来就出得来，占词位有害
#
#   明确【不收】的：主人、哥哥、前辈、先生、哥哥大人这类角色称呼
#   —— 同一批语料里「哥哥」在两个作品指不同的人，放进全局表会把
#   别的作品的人名硬拽过来（v1.29 已经踩过「社长」的坑）。
#
#   新增词及语料证据（频次/跨作品数）：
#     摩擦 41/2、乳头 16/2、一起高潮 19/2、耳朵 16/4、咕啾 12/2、
#     按摩 11/3、耳朵里面 10/3、屁股 9/4、抽插 8/2
_HOTWORDS = (
    "肉棒,小穴,舒服,去了,高潮,舔,精液,射精,口交,乳交,"
    "摩擦,抽插,乳头,耳朵,耳朵里面,屁股,按摩,一起高潮,咕啾"
)


# ─────────────────────────────────────────────────────────────
# 【诊断版专用】崩溃现场记录（v1.29.1-debug）
#
# 背景：用户的 3080 Ti Laptop 机器在第4步推理约 14 秒时崩溃，
#   退出码 -1073740791（0xC0000409 = __fastfail，进程级强杀，
#   Python 捕获不到任何异常），且【内存充足】（提交额度可用 48 GB，
#   语音识别只需约 5 GB）。原来的日志只留下「退出码」三个字，
#   完全不知道崩在做什么。
#
# 这版把「崩之前的最后动作」逐行落盘到 _诊断.txt，每写一行都 flush：
#   · 阶段标记：加载模型 → 建解码窗口 → 调 transcribe → 开始遍历 segments
#   · 进度：每 PROGRESS_EVERY 段记一次「第几段 / 第几秒 / 提交内存 / 显存」
#   · 可捕获异常：MemoryError / CUDA error 这类能抓到的，连 traceback 一起写
#
# __fastfail 本身抓不到（它不经过 Python 异常机制），但「最后一行写到哪里」
# 足以定位崩溃点。
# ─────────────────────────────────────────────────────────────
# 诊断文件写到哪里：
#   优先 ASMR_DATA_DIR（Rust 侧明确告诉 Python「该往哪写」的可写目录），
#   没有才退回 cwd。
#
#   为什么不能只用 cwd：backend.rs 起 Python 时 .current_dir(work_dir)，
#   那是【程序安装目录】。装进 Program Files 后那里不可写，诊断文件
#   一个字都写不出来 —— 而 _diag() 的异常是静默吞掉的，用户会拿到一个
#   空的/根本没有的 _诊断.txt，白跑一趟。
_DIAG_DIR = os.environ.get("ASMR_DATA_DIR", "").strip() or os.getcwd()
_DIAG_PATH = os.path.join(_DIAG_DIR, "_诊断.txt")
_DIAG_PROGRESS_EVERY = int(os.environ.get("ASMR_DIAG_EVERY", "10"))

# ★ 诊断功能由环境变量 ASMR_DIAG=1 开启（默认关闭）。
#
#   为什么做成开关而不是直接写死：
#     正式版不该在用户目录里多出一个 _诊断.txt，也不该每 10 段就开一次文件
#     + 起一次 nvidia-smi 子进程（那是明显的额外开销）。
#     诊断版由 Rust 侧传入 ASMR_DIAG=1（见 backend.rs 的 .env(...)），
#     两个版本共用同一份 Python 脚本，只是编译时打的开关不同。
_DIAG_ON = os.environ.get("ASMR_DIAG", "0") == "1"


def _diag(msg):
    """写一行诊断并立刻 flush —— 进程被强杀时缓冲区里的内容会丢。"""
    if not _DIAG_ON:
        return
    try:
        import datetime as _dt
        with open(_DIAG_PATH, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"[{_dt.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {msg}\n")
            f.flush()
    except Exception:
        pass


def _mem_now():
    """返回 (可用物理 GB, 可提交 GB)，读不到给 (0,0)。"""
    if not _DIAG_ON:
        return (0.0, 0.0)
    try:
        import ctypes
        from ctypes import wintypes

        class _MS(ctypes.Structure):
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

        st = _MS()
        st.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return (st.ullAvailPhys / 1024 ** 3, st.ullAvailPageFile / 1024 ** 3)
    except Exception:
        pass
    return (0.0, 0.0)


def _vram_now():
    """nvidia-smi 读当前显存占用，失败返回空串。"""
    if not _DIAG_ON:
        return ""
    try:
        import subprocess as _sp
        o = _sp.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5)
        line = o.stdout.strip().splitlines()[0]
        used, total = [x.strip() for x in line.split(",")]
        return f"{used}/{total} MiB"
    except Exception:
        return "?"


if _DIAG_ON:
    _diag(f"===== 诊断版启动 pid={os.getpid()} =====")
    _diag(f"Python {sys.version.split()[0]}  平台 {sys.platform}")
    _diag(f"device={config['device']} compute_type={config.get('compute_type')}")


def _load_extra_hotwords(stem):
    """按作品补充热词（v1.17.1）。

    读取工作目录（程序根目录）下的两个可选文件：
        hotwords.txt            对所有作品生效的补充词
        hotwords_<stem>.txt     只对某个音频生效（stem = 音频文件名）

    每行一个词，也支持逗号分隔；# 开头是注释。

    为什么必须按作品：人名/地名是作品级的（例如「凪咲」「三野轮凪咲」），
    塞进全局 _HOTWORDS 会污染其他作品 —— 别的作品可能把角色名硬拽过来
    （千问 review 指出过）。
    实测：把「凪咲/神社/巫女/迷途者」按作品加进去后，
    「渚沙」错译从 6 次降到 0，「神社」从 0 次变回 2 次。
    """
    words = []
    cwd = os.getcwd()
    files = [os.path.join(cwd, n) for n in ("hotwords.txt", f"hotwords_{stem}.txt")]

    # ★ v1.40.1：hotwords.d/组名.txt —— 同一系列多个文件共用一组术语。
    #
    #   现有的 hotwords_<stem>.txt 是逐文件的：RJ277717 有 7 个音频就得复制
    #   7 份。这里多支持一种“按模式匹配”：文件名就是模式，只要它出现在音频文件名里
    #   就加载进来。例：hotwords.d/RJ277717.txt 对 RJ277717_01.wav、RJ277717-序章.wav 都生效。
    #
    #   为什么不用“目录级”（素材同目录放一份 hotwords.txt）：第 4 步拿到的
    #   audio_path 已经是 1audio 里的 wav，原始素材目录在这里拿不到。
    _hd = os.path.join(cwd, "hotwords.d")
    if os.path.isdir(_hd):
        try:
            for _fn in sorted(os.listdir(_hd)):
                if not _fn.lower().endswith(".txt"):
                    continue
                _pat = _fn[:-4].strip()
                if _pat and _pat in stem:
                    files.append(os.path.join(_hd, _fn))
        except Exception:
            pass

    for p in files:
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8-sig") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    for w in ln.replace("，", ",").split(","):
                        w = w.strip()
                        if w and w not in words:
                            words.append(w)
        except Exception:
            pass
    return words


# ─────────────────────────────────────────────────────────────
# 心跳：给"要等很久又没有任何输出"的操作配一个后台报时线程。
#
# 为什么需要：加载模型（RoFormer / pyannote / whisper）期间脚本一行都不打印，
# 界面上的进度条也不动。用户盯着一个毫无变化的窗口，会以为程序卡死了。
# 有了这个，每 3 秒会有一行带秒数的输出流到界面，证明它还在干活。
#
# 用 daemon 线程 + Event：主流程一结束就 stop()，线程自己退出，不用 join。
# flush=True 是必须的 —— 否则输出会攒在缓冲区里，界面还是看不到。
# ─────────────────────────────────────────────────────────────
import threading as _hb_threading
import time as _hb_time


class Heartbeat:
    def __init__(self, label):
        self.label = label
        self._stop = _hb_threading.Event()
        self._t0 = _hb_time.time()
        self._thread = _hb_threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(3):
            print(f"  [等待] {self.label} 已用 {_hb_time.time() - self._t0:.0f} 秒 ...", flush=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        return False

extensions = ("wav", "mp3", "aac")
pattern = os.path.join(config["path"]["audio"], "*.*")
files = [
    f for f in glob.glob(pattern)
    if f.lower().endswith(extensions)
]

if not files:
    # 第3步可能因为「无语音 / 短音频」跳过了这个文件，没有产出 1audio。
    # 第3步真失败会以非 0 退出码中止流水线（见 b_分离人声.py 末尾），
    # 所以能走到这里就说明是「跳过」而不是失败 —— 正常结束，继续下一个。
    print("[跳过] 没有可识别的音频（第3步已跳过该文件），流水线继续")
    sys.exit(0)

import re as _re


# ─────────────────────────────────────────────────────────────
# 字幕显示时长修正（v1.7.1）
#
# 症状：成片字幕里，一句话说完后字幕还一直挂着，直到下一句出现才换。
#   实测真实产物：一条 "好的 拜托了" 挂了 220 秒，一条
#   "好厉害 接吻的声音好厉害 想要更多" 挂了 143 秒；96% 的字幕
#   end 恰好等于下一条的 start。
#
# 根因（不是识别质量问题）：
#   VAD 前置之后，Whisper 拿到的是【去掉静音的压缩音频】。它先在
#   压缩坐标里解码，再用 restore_speech_timestamps 把时间戳映射回
#   原始时间轴 —— 映射公式是 total_silence_before + t，于是 segment
#   跨越的【段间静音】全被算进了这条字幕的显示时长。
#   更糟的是 Whisper 常把 segment.end 推到 30 秒解码窗口的末尾：
#   语音占比只有 15%~40% 时，压缩音频的 30 秒 = 原音频 75~220 秒。
#   两者叠加，就出现了"一句话挂几分钟"。
#
# 修法：写盘前给每条字幕算一个最长合理时长 ——
#   · high = 0.90 秒/字 + 0.8 秒 —— 慢语速上限（实测 p90 = 0.89 秒/字，
#     取这个值是为了【不误杀正常长句】）
#   · low  = 0.30 秒/字 + 0.6 秒 —— 正常语速保底，避免 VAD 段太短时
#     字幕闪一下就没
#   · 该字幕 start 所在 VAD 段的结尾 —— 真实语音边界，跨静音就截这里
# 最后再夹到"下一条字幕 start"之前，保证不重叠。
# ─────────────────────────────────────────────────────────────
def _speech_tail(start, vad_subs, gap=0.9, max_span=20.0):
    """返回「从 start 这一口气说到哪」：start 所在段起，向后把间隔
    <= gap 的段连起来，取最后一个段末。

    ASMR 里一口气说好几句、中间几乎不换气时，VAD 会切成很多小段。
    只看 start 所在的那一段，就会把「话还没说完」的地方当成句尾。
    v1.24.2 实测：191 条字幕里 29 条（15.2%）的 end 早于本条覆盖范围
    内最后一个语音段末，最多早 4.17 秒 —— 用户听到的就是这句抱怨。
    """
    idx = None
    for i, seg in enumerate(vad_subs):
        if seg[0] - 0.25 <= start <= seg[1] + 0.25:
            idx = i
            break
    if idx is None:
        return None
    tail = vad_subs[idx][1]
    for seg in vad_subs[idx + 1:]:
        va, vb = seg[0], seg[1]
        if va - tail <= gap and vb - start <= max_span:
            tail = vb
        else:
            break
    return tail


def _build_clip_timestamps(vad_subs, gap_merge=1.2, max_len=15.0, short_pad=0.0):
    """把 VAD 段合并成「解码窗口」列表，返回 [(start, end), ...]。

    ★ v1.28.8 核心修复：一条字幕横跨几十秒的根因和解法。

    根因（在 faster_whisper\vad.py 的 collect_chunks 里）：
      原来走的是 vad_filter=True + patch 注入 VAD 段。collect_chunks 会用
      max_duration=chunk_length（30 秒）把【多个 VAD 段拼进同一个解码窗口】，
      段间静音被整段去掉 —— 解码器看到的是「连续语流」，于是输出一条
      横跨 30 秒的 segment；restore_speech_timestamps 再把首末词映射回
      原始时间轴，字幕就跟着横跨 30 秒，中间的静音全被算进显示时长。

    实测（02 号文件 980s，注入项目 VAD 后 101 条）：
      最长一条 34.5s，>15s 有 7 条；词级时间戳 25.6% 是零宽度、
      8.5% 明显不合理（1 个字占 1.9 秒），说明词时间是被摊平出来的假数据。

    解法：改用 clip_timestamps 传扁平时间点列表。这条路径
    （transcribe.py:426-451）【不经过 collect_chunks】，每个 clip 独立成
    一个解码窗口，所以一条 segment 不可能横跨多个 VAD 段。

    参数：
      gap_merge — 相邻 VAD 段落间隔小于它才合并（同一口气/一口气说几句，
                  VAD 会切碎，合并回去才不会把一句话拆成两条字幕）
      max_len   — 单个窗口最长秒数。超过就断开，保证一条字幕不会太长。
                  实测 15 秒时最长条 10.8s、无 >15s 条目。
      short_pad — ★ v1.28.9：默认 0.0（不补边）。留作实验开关。

    ★ v1.28.9 关于 short_pad 的结论：**实测证明补边有害，默认关闭。**
      最初的想法是：03 号文件 78.31s 处 VAD 只判 0.39 秒、前后各是长静音，
      单独解码时 whisper 会顺着 initial_prompt 编出 92 个字。于是想「给它
      补点上下文，让它听到前后在说什么」。
      拿 0.0 / 0.3 / 0.5 / 1.0 四档实测（同一文件、同参数）：

        short_pad=0.0  幻觉 0 条   38.56s ->「结束」      78.31s ->「谢谢你 社长」
        short_pad=0.3  幻觉 0 条   38.26s ->「诶」
        short_pad=0.5  幻觉 0 条   38.06s ->「变态」
        short_pad=1.0  幻觉 2 条   37.56s ->「肉棒大人 射出来 射出来…」17字/0.37s
                                   151.55s ->「请把精液射给我吧」8字/0.39s

      结论：补边非但没压住幻觉，反而**把幻觉从 0 条变成 2 条** ——
      补进来的邻居语音和静音让解码器听到更多上下文，更容易顺着成人向
      prompt 续写；同时把原本干净的短句（「结束」「呵呵」）也搅乱了。
      所以默认 short_pad=0.0，真正的防线是下面的幻觉拦截
      （按 VAD 真实语音时长算语速，离谱就丢）。
      这个参数保留着，方便以后有人想再试别的取值。
    """
    if not vad_subs:
        return []

    clips = []
    cur_a, cur_b = float(vad_subs[0][0]), float(vad_subs[0][1])
    for seg in vad_subs[1:]:
        a, b = float(seg[0]), float(seg[1])
        # ★ 注意：先判断「合并后是否超长」，但单个 VAD 段本身就可能 > max_len
        #   （实测最长的一个 VAD 段 26.9 秒）。那种情况下不能因为「已经超了」
        #   就把它和后面的段拼在一起 —— 单独成窗口即可，让它自己超长。
        merged_len = max(b, cur_b) - cur_a
        cur_len = cur_b - cur_a
        if a - cur_b <= gap_merge and merged_len <= max_len:
            cur_b = max(cur_b, b)
        else:
            clips.append((cur_a, cur_b))
            cur_a, cur_b = a, b
    clips.append((cur_a, cur_b))

    # ★ v1.28.9：孤立极短窗口补上下文（原地扩边，不新增窗口）。
    if short_pad > 0:
        out = []
        for i, (a, b) in enumerate(clips):
            d = b - a
            if d >= 0.8:
                out.append((a, b))
                continue
            prev_b = clips[i - 1][1] if i > 0 else 0.0
            next_a = clips[i + 1][0] if i + 1 < len(clips) else float("inf")
            # 只补到不碰上邻居为止，避免把邻居的音频混进本窗口
            pa = max(prev_b + 0.05, a - short_pad)
            pb = min(next_a - 0.05, b + short_pad)
            out.append((pa, pb))
        clips = out

    return clips


def _cap_row_end(start, end, text, vad_subs):
    """给一条字幕算合理的 end；vad_subs 是原始音频上的 VAD 段。

    v1.24.2 改了两处：
      · 段末不再只看 start 所在那一段，而是用 _speech_tail 把同一口气的
        连续段连起来（一句话被 VAD 切碎时不至于提前收尾）
      · 原来「只缩不伸」（end 一律 min(end, cap)），导致 whisper 偏早的
        end 原封不动写盘；现在允许把 end 补到段末，单条最多补 1.2 秒，
        差值超过 2 秒的多半是 ASR 漏词/误检，保持原样不硬补。
    """
    n = len(text.replace(" ", ""))
    low = 0.30 * n + 0.6
    # v1.28.2：high 从 0.90n+0.8 放宽到 1.30n+1.8。
    #   原因：这里数的是【中文字数】，但真实语音时长由日语音节数决定。
    #   中文译文普遍比日文短（「姐姐你回来啦」6 字对应「お姉さんおかえり」10 音节），
    #   按中文字数估时长必然偏短 → 用户听到「话还没说完字幕就消失」。
    high = 1.30 * n + 1.8
    cap = start + high

    seg_end = _speech_tail(start, vad_subs)
    if seg_end is not None:
        # ★ v1.28.3 关键修正：真实语音边界优先。
        #   原来是 cap = min(cap, max(seg_end, start + low)) —— 把「按字数
        #   估出来的 high」当成天花板，即使 VAD 明确说这段语音还在继续，
        #   超过 high 的部分照样被切掉 → 「话没说完字幕就消失」。
        # ★ v1.28.7：不再用 VAD 段尾当唯一天花板。
        #   原来的 cap = min(max(seg_end, ...), start+20) 会出问题：whisper 的
        #   end 来自解码对齐，通常比 VAD 更贴近真实说话结束；而 VAD 对耳语 /
        #   气声 / ASMR 背景音不敏感，段尾常早于实际收尾 → 字幕在 whisper
        #   认为还在说的位置就被切掉，用户听到「话没说完字幕就消失」。
        #   现在：取 VAD 段尾、字数下限、whisper 自己的 end 三者最大，但整体
        #   再压一道「按字数算的宽松上限」= start + max(6, 0.75n + 6)：
        #   3 个字最多 9 秒、23 个字最多 23 秒 —— 既有足够余量，又不会出现
        #   「很不错」这种三个字挂 30 秒的情况。
        _soft = start + max(6.0, 0.75 * n + 6.0)
        cap = min(max(seg_end, start + low, min(end, start + 30.0)), _soft)
        if end < seg_end:
            # ★ v1.28.4：补长上限从 2.5 秒放宽到 5.0 秒 —— ASMR 里 whisper
            #   经常把一句长耳语的 end 判在句中，VAD 才是真实结束点。
            end = max(end, min(seg_end, end + 5.0))

    return min(end, cap)


audio_tasks = []
# ★ v1.30.7：模块级也要读一次 ASMR_FULL_NOVAD。
#
#   关掉 VAD 之后 2vad/*.srt 不再是必需产物（那一步本来只是给 whisper
#   注入 clip 时间轴）。不读这个变量的话，ASMR_FULL_NOVAD=1 会死在
#   「跳过：找不到 VAD 字幕文件」——整批什么都不做，退出码还是 0。
# ★ v1.30.8：**改为默认开启**。实测（5 素材 440 条字幕，人工 vtt 为标尺）：
#   关掉 VAD 后人工字幕覆盖率 71.0% → 87.0%、漏译 0.85 分钟 → 0.07 分钟、
#   相似度 <0.4 的段 58% → 32%。代价是 2.3% 的段有时间漂移、少量拟声段多出字，
#   净收益远大于代价（详见 docs/ASMR语料v9v10报告.md 与 _bili_ocr 的实测脚本）。
#   ASMR_FULL_NOVAD=0 可回到旧的 VAD 分段行为。
_NOVAD_ENV = os.environ.get("ASMR_FULL_NOVAD", "1").strip().lower()
_NOVAD_MODULE = _NOVAD_ENV not in ("0", "off", "no", "false")
for file_str in files:
    file_path = Path(file_str)
    raw_stem = file_path.stem

    # ★ v1.7：VAD 现在跑在【原始音频】上，所以它的产物名是原始 stem
    #   （例：test60s.srt），而 1audio 里的分离结果叫
    #   test60s_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav。
    #   要把那个后缀剥掉才能对上 VAD 的文件名。
    #   不剥的话会提示「跳过：找不到 VAD 字幕文件」然后整批什么都不做，
    #   而退出码还是 0 —— 实测踩过这个坑。
    _m = _re.match(r"^(.+?)_\(Vocals\)", raw_stem)
    basename = _m.group(1) if _m else raw_stem

    vad_log_path = os.path.join(config["path"]["vad"], f"{basename}.srt")
    # ASR 输出仍用完整名字（下游 finalize 靠它找视频）
    asr_log_path = os.path.join(config["path"]["asr"], f"{raw_stem}.srt")

    if not _NOVAD_MODULE and not os.path.exists(vad_log_path):
        print(f"跳过：找不到 VAD 字幕文件 {vad_log_path}")
        continue
    audio_tasks.append((str(file_path), vad_log_path, asr_log_path))

print('设备:', config["device"], '类型:', config["compute_type"])


# 2. 定义补丁函数（用于注入你之前 VAD 得到的时间轴）
def get_custom_vad_patch(audio, vad_parameters=None):
    if hasattr(faster_whisper.vad, "_custom_segments"):
        segment_count = len(faster_whisper.vad._custom_segments)
        print(f"  [Patch Success] 注入来自 SRT 的 {segment_count} 个片段")
        return faster_whisper.vad._custom_segments
    print("  [Patch Warning] 未发现预设片段数据！")
    return []


# ★ v1.27.4 / v1.29：加载模型前先确认「提交内存」够。
#   实测（26:55 素材，RTX 5070，float16）：ASR 阶段
#     WorkingSet 峰值 3.55 GB，Commit 峰值 5.26 GB
#   用物理内存判会放行，然后在中途 malloc 失败（DefaultCPUAllocator:
#   not enough memory），表现为 0xC0000409 或退出码 1 ——
#   用户看到的是「第4步失败」，但真正原因是页文件/提交额度不够。
def _memory_status():
    """返回 (可用物理, 还可提交) 字节数，读不到返回 (0, 0)。"""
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
            return int(st.ullAvailPhys), int(st.ullAvailPageFile)
    except Exception:
        pass
    return 0, 0


_phys0, _commit0 = _memory_status()

# ─────────────────────────────────────────────────────────────
# ★ v1.29：内存不足时【自动降级】，不再直接退出。
#
#   背景（真实用户案例，2026-11-01）：
#     一台 RTX 3080 Ti Laptop + 32 GB 内存的机器，跑 27 分钟 / 284 个 VAD 段
#     的素材，第 4 步开始推理后 14 秒崩溃，退出码 -1073740791（0xC0000409）。
#     进度条停在 0%，一条字幕都没出 —— 因为崩在推理刚开始的 malloc 上。
#
#   根因是「提交内存」不足：malloc 记账看的是【物理内存 + 页文件】这个池子，
#   不是任务管理器的「可用物理内存」。页文件设小了，可用物理还剩 15 GB 时
#   依然可能分配失败，而 ctranslate2 在 C++ 层分配失败会走 __fastfail，
#   直接杀进程，不会抛可捕获的异常。
#
#   v1.27.4 的做法是「检测到不足就报错退出」—— 用户被拦下，什么也做不了。
#   v1.29 改成三级降级：只要还没到「连 int8 都跑不动」的地步，就自动降精度
#   继续跑，并在日志里说明原因和代价。
#
#   为什么降 compute_type 能救：
#     float16    → Commit 峰值约 5.3 GB（基线）
#     int8_float16 → 权重减半，Commit 峰值约 2.5~3 GB，直接腰斩
#   代价是速度慢约 20%、个别词准确度略降 —— 但总比崩掉强。
# ─────────────────────────────────────────────────────────────
def _gib(n):
    return n / 1024 ** 3


# 各档位的提交额度需求（GB）。
#   float16       —— 实测 26:55 素材峰值 5.26 GB，留余量取 5.0
#   注解：门槛【略低于】峰值是有意的 —— 峰值是短时尖峰，卡在均值附近
#   既能拦住确定跑不动的机器，又不会把刚好够用的机器误拦。
_NEED_F16 = 5.0
_NEED_I8 = 2.8   # int8 大约减半后再留一点余量
# 连 int8 都拿不到这么多时，才真的没救（交给兼容模式）
_NEED_MIN = 1.8

_degraded = None   # None / "int8_float16"

if _commit0 and _commit0 < int(_NEED_F16 * 1024 ** 3):
    if _commit0 >= int(_NEED_I8 * 1024 ** 3):
        # 能跑 int8 —— 自动降级
        _degraded = "int8_float16"
        print(f"[内存] 提交额度不足：需要约 {_NEED_F16:.1f} GB，"
              f"当前只能再拿到 {_gib(_commit0):.2f} GB")
        print(f"[内存] 已自动降级为 int8_float16（权重减半，提交占用约 {_NEED_I8:.1f} GB）")
        print("[内存] 代价：识别速度慢约 20%，个别词准确度可能略降")
        print("[内存] 想用回原来的速度：此电脑→属性→高级系统设置→性能设置→高级→"
              "虚拟内存→改成「系统管理的大小」或手工 32768 MB，重启后再试")
    elif _commit0 >= int(_NEED_MIN * 1024 ** 3):
        # 连 int8 都很勉强 —— 还是试一把，但把风险说清楚
        _degraded = "int8_float16"
        print(f"[内存] 提交额度很紧张：需要约 {_NEED_F16:.1f} GB，"
              f"当前只有 {_gib(_commit0):.2f} GB")
        print(f"[内存] 仍将尝试 int8_float16（最低需求约 {_NEED_MIN:.1f} GB），但可能中途失败")
        print("[内存] 如果这一步还是崩，请调大虚拟内存，或改用兼容模式")
    else:
        # 真的没救：明确报错退出，别让用户白等
        print(f"[失败] 内存严重不足：语音识别最低需要约 {_NEED_MIN:.1f} GB 提交额度，"
              f"当前只能再拿到 {_gib(_commit0):.2f} GB")
        print("       这是「提交内存」不足 —— 虚拟内存（页文件）设得太小或被关闭了。")
        print("       注意：任务管理器里的「可用物理内存」看着够并不能说明问题，")
        print("             malloc 记账看的是「物理内存 + 页文件」的合计额度。")
        print("       修法：此电脑→属性→高级系统设置→性能设置→高级→虚拟内存→"
              "改成「系统管理的大小」或手工 32768 MB，重启后再试。")
        print("       也可以改用兼容模式（内存需求约 1~2 GB）。")
        sys.exit(1)
else:
    if _commit0:
        print(f"[内存] 提交额度 {_gib(_commit0):.1f} GB，满足语音识别需求")


# 3. 初始化 Whisper 模型
_compute = config["compute_type"]
if _degraded:
    _compute = _degraded
    print(f"[内存] 本次使用 compute_type = {_compute}")

_diag("→ 开始加载 WhisperModel")
with Heartbeat("加载语音识别模型"):
    model = WhisperModel(
        model_size_or_path=config["model"]["asr"],
        device=config["device"],
        compute_type=_compute,
        download_root=config["path"]["model"]
    )
_diag(f"✓ WhisperModel 加载完成  提交可用 {_mem_now()[1]:.1f} GB  显存 {_vram_now()}")

# 4. 开始推理循环
emit("stage", "start", 4)
_total_tasks = len(audio_tasks)
for _task_idx, (audio_path, vad_log_path, asr_log_path) in enumerate(audio_tasks, 1):
    emit("file", _task_idx, _total_tasks, Path(audio_path).name)
    print(f"\n开始推理: {Path(audio_path).name}")

    # 按作品补充热词（hotwords.txt / hotwords_<stem>.txt）
    _stem = _re.sub(r"_\(Vocals\).*$", "", Path(audio_path).stem)
    _extra = _load_extra_hotwords(_stem)
    _hw = ",".join([w.strip() for w in _HOTWORDS.split(",") if w.strip()] + _extra)
    if _extra:
        print(f"  [热词] 按作品补充 {len(_extra)} 个：{','.join(_extra)}")

    # 加载 VAD 得到的片段
    vad_subs = read_srt(vad_log_path)
    custom_chunks = []
    sr = config["vad"]["sample_rate"]  # 16000

    # ★ v1.30.3：智能切块 —— 在语音间隙切分，而不是硬切 30 秒。
    #
    #   问题：whisper 的 30 秒解码窗口如果正好落在词中间，首尾音节会
    #   丢失、时间轴会偏移（这是全量模式长期存在的坑）。
    #
    #   做法（移植自 TransWithAI ChickenRice 引擎，MIT）：
    #   把 VAD 段先拼成"连续块"，切点落在决策窗内【最长的语音间隙】
    #   中点；连续说话找不到间隙时才退化为硬切。
    #
    #   开关：ASMR_NO_SMART_SPLIT=1 可退回旧行为（便于对比排查）。
    _spans = [(_a, _b) for _a, _b, _t in vad_subs]
    _total = _spans[-1][1] if _spans else 0.0
    if os.environ.get("ASMR_NO_SMART_SPLIT", "").strip() == "1":
        _chunks_sec = _spans
    else:
        try:
            from whisper_split import create_contiguous_chunks
            _ck = create_contiguous_chunks(_spans, 30.0, _total,
                                           split_window_factor=0.4)
            _chunks_sec = [(c.start, c.end) for c in _ck]
            if len(_chunks_sec) != len(_spans):
                print(f"  [切块] {len(_spans)} 个 VAD 段 → "
                      f"{len(_chunks_sec)} 个解码窗口（切点落在语音间隙）")
        except Exception as _e:
            print(f"  [切块] 智能切块不可用（{type(_e).__name__}），退回原逻辑")
            _chunks_sec = _spans

    for _a, _b in _chunks_sec:
        custom_chunks.append({
            'start': int(_a * sr),
            'end': int(_b * sr)
        })

    # 临时挂载到 faster_whisper 模块上
    faster_whisper.vad._custom_segments = custom_chunks

    # ★ v1.28.8：改用 clip_timestamps，让每个 VAD 段（按 gap_merge/max_len
    #   合并后）各自成为一个解码窗口。
    #
    #   原来走 vad_filter=True + patch 注入 VAD 段，会经过 vad.py 的
    #   collect_chunks：它用 max_duration=chunk_length（30s）把【多个 VAD 段
    #   拼进同一个窗口】，段间静音被去掉 → 解码器看到连续语流 → 输出一条
    #   横跨 30 秒的 segment，中间的静音全被算进字幕时长。
    #   实测 02 号文件最长一条 34.5s、>15s 有 7 条，就是这个机制造成的。
    #
    #   clip_timestamps 走的是另一条路径（transcribe.py:426-451），
    #   【不经过 collect_chunks】，每个 clip 独立解码，所以一条 segment
    #   不可能横跨多个 VAD 段 —— 这才是「字幕提前消失」的根治。
    _clips = _build_clip_timestamps(vad_subs)
    _clip_flat = []
    for _ca, _cb in _clips:
        _clip_flat.extend([round(_ca, 3), round(_cb, 3)])
    _use_clip = bool(_clip_flat)

    # ★ v1.30.7 试验：ASMR_FULL_NOVAD=1 时完全不用 VAD/分段，整段交给 whisper。
    #
    #   为什么试这个：拿 5 个带人工中文字幕的素材，以人工时间轴为标尺实测
    #   （whisper-large-v2-translate-zh + 生产同参数）：
    #     切分方式              人工覆盖   有效占比 漏译      真空段   最长段
    #     Silero VAD（旧默认）   71.0%     68.6%    0.85min  0.00min  226s
    #     不切（本开关）          87.0%     79.5%    0.07min  0.59min   30s
    #     ASMR VAD（现生产）      70.4%     79.0%    0.47min  0.20min   12s
    #   即 ASMR VAD 调的是「选得准」，不是「选得全」；不切反而覆盖最高、
    #   漏译最少，段长也没有失控（最长 30s，_hard_cap_20s 会再切）。
    #   「真空段」逐条看过，是人工字幕省略掉的喘息/拟声（`嗅嗅`、
    #   `嘶噜嘶噜`、`啊 咿 哈`），不是幻觉。
    #   默认关闭，留作 A/B 开关；验证充分后改默认。
    if _NOVAD_MODULE:
        _clips = []
        _clip_flat = []
        _use_clip = False
        _NOVAD = True
        print(f"  [分段] 不分段（默认行为），整段交给 whisper；ASMR_FULL_NOVAD=0 可回到 VAD", flush=True)
    else:
        _NOVAD = False

    if _clips:
        print(f"  [分段] {len(vad_subs)} 个 VAD 段 → {len(_clips)} 个解码窗口"
              f"（最长 {max(b - a for a, b in _clips):.1f}s）")

    _pj_starts = [c[0] for c in _clips] if _clips else []
    _pj("d", _task_idx - 1, _total_tasks, f"开始 {Path(audio_path).name}",
        pct=(_task_idx - 1) / max(1, _total_tasks) * 100.0)

    _diag(f"→ 准备调用 transcribe  窗口 {len(_clips)} 个  clip_flat {len(_clip_flat)} 个"
          f"  提交可用 {_mem_now()[1]:.1f} GB  显存 {_vram_now()}")

    # clip_timestamps 与 vad_filter 互斥：给了 clip_timestamps 后 vad_filter 被忽略。
    # 保留 patch 作为兜底 —— 老版本 faster-whisper 若不走 clip 分支仍能工作。
    with patch(
            "faster_whisper.transcribe.get_speech_timestamps",
            side_effect=get_custom_vad_patch
    ):
        segments, _ti = model.transcribe(
            audio=audio_path,
            language="ja",
            task='translate',
            # 解码束宽。faster-whisper 默认 5，不传就是 5。
            # 用环境变量 ASMR_BEAM 临时试更小的值（2 / 1），默认仍是 5。
            beam_size=int(os.environ.get("ASMR_BEAM", "5")),
            # ★ v1.28.8：clip_timestamps 优先；为空时退回 vad_filter。
            # ★ v1.30.7：ASMR_FULL_NOVAD=1 时 _clip_flat 被清空且 vad_filter
            #   必须同时关掉 —— 否则会退回 Silero VAD（比现状更差）。
            # ★ v1.30.7（踩坑）：这里必须传空字符串，不能传 None。
            #   faster-whisper 1.2.1 的 seek_points 计算写成
            #     [round(ts*...) for ts in options.clip_timestamps]
            #   None 会直接抛 TypeError: 'NoneType' object is not iterable。
            #   传 "" 会走 isinstance(str) 分支切成 []，再补成 [(0, 全部)]，
            #   正好等于「整段交给 whisper」——就是 novad 想要的效果。
            clip_timestamps=_clip_flat if _clip_flat else "",
            vad_filter=(not _NOVAD),  # 给了 clip 时会被忽略，保留作兜底
            # ★ v1.17.1：关闭跨段上下文（原来是 True）。
            #
            #   拿 R4222 官方中文字幕（8 轨，529 句）逐轨对比实测：
            #     True ：字数覆盖 72%，短句大量被并进上一句，
            #            还出现 3 次「渚沙」（应「凪咲」）
            #     False：字数覆盖 85%，短句漏译明显减少，错译 0 次
            #   代价：一句话被拆成多条时没有前文可参考；实测句子仍通顺。
            condition_on_previous_text=False,
            initial_prompt=_INITIAL_PROMPT,
            hotwords=_hw,
            # ★ v1.40.5：词级时间戳（DTW 对齐）。
            #
            #   全量模式关掉 VAD 后（ASMR_FULL_NOVAD=1），whisper 是在整段音频
            #   上解码的，它自己猜每句话从第几秒到第几秒 —— 内容听得对、位置
            #   标错。实测 RJ01556415 Track-01：296 秒的台词被标到 306 秒，
            #   连带后面三条整体错开一格（用户 m24008 截图）。
            #
            #   打开 word_timestamps 后 faster-whisper 会走一次 DTW，把解码
            #   出来的 token 逐个对齐到音频帧上，segment 的 start/end 由词的
            #   时间推出来。同一段实测：
            #     没有 → 306.0-311.0 喂 你那是什么表情？都快哭出来了啊？
            #     有   → 298.28 你那表情是什么意思？ / 300.42 都快要哭出来了呀
            #   与 Haas-ja 听出的「ねえ、その顔なに?」「泣きそうになってるじゃん」
            #   逐句对上。
            #
            #   代价：多了 DTW 这一步，整篇 618 秒素材从约 95 秒变成约 130 秒；
            #   段数也会略多（93 → 104）—— 这是切分变细，对观众是好事。
            #   ASMR_WORD_TS=0 可关（关掉退回旧的窗口猜法）。
            word_timestamps=(os.environ.get("ASMR_WORD_TS", "1") != "0"),
            # ★ v1.40.6：max_initial_timestamp 实测「不能设大」。
            #
            #   TransWithAI/Faster-Whisper-TransWithAI-ChickenRice 的
            #   generation_config.json5 里写着 "max_initial_timestamp": 30，
            #   但本机实测（RJ01556415 Track-01，618 秒，只改这一个参数）：
            #     30 → 95 条，最后一条停在 580.56 秒（漏掉末尾 38 秒）
            #      1 → 103 条，最后一条 615.42 秒（完整到结尾）
            #   而且 292~312 秒那几条的时间戳两版几乎一样（298.24 vs 298.32），
            #   说明这一项在 word_timestamps=True 下会被 DTW 对齐覆盖，
            #   治不了时间轴，却会吃掉尾部内容。所以保持 faster-whisper 默认 1.0。
            #   ASMR_MAX_INIT_TS 留作以后实验用。
            max_initial_timestamp=float(os.environ.get("ASMR_MAX_INIT_TS", "1")),
            log_progress=True
        )

        # ★ 关键：faster-whisper 的 transcribe 返回的是【惰性生成器】——
        #   调用那一刻并不推理，真正跑起来是开始迭代 segments 的时候。
        #   用户就是崩在这里，所以下面每 N 段打一次点。
        _diag("→ 开始遍历 segments（真正的推理从这里开始）")
        raw_rows = []
        _seg_i = 0
        # ★ v1.30.3：运行时状态采集（GPU 或 CPU 指标 + 吞吐）。
        #   和兼容模式同一套采集器，按【实际推理设备】选指标源：
        #     · CUDA  → 显卡 SM 频率 / 利用率 / 显存
        #     · CPU   → CPU 频率 + 占用核数
        #   全量/精简模式是 whisper（不走 llama-server），所以吞吐
        #   用【音频处理倍速】而不是 tok/s —— 那才是这里的真实指标。
        _probe = None
        _probe_dev = config["device"]
        if _STATUS_OK:
            try:
                _probe = _StatusProbe(0, _probe_dev, os.getpid())
                print(f"[状态] 采集已启用（设备={_probe_dev}）", flush=True)
            except Exception as _e:
                print(f"[状态] 采集不可用（{type(_e).__name__}）", flush=True)
        _st0 = time.time()
        _st_dur = max(0.1, float(len(wav16) if 'wav16' in dir() else 1))
        # ★ v1.30.9：novad 模式下补回「whisper 结尾套话 + 同句刷屏」拦截。
        #
        #   背景（用户 2026-11-26 截图）：v1.30.6 跑 04 号文件时，实时预览里
        #   630.00 / 660.00 / 690.00 秒**每 30 秒**各吐一条「感谢您的视听」。
        #   那就是 whisper 的 decode 窗口长度，说明它在静音/音效段一遍遍
        #   幻觉出训练数据里的 YouTube 结尾字幕。
        #
        #   为什么旧拦截没挡住：`if _use_clip and _clip_flat:` 那一整块
        #   （短窗口长幻觉 / 短条过滤 / 结束词过滤）在 novad 下 _clip_flat
        #   是空列表，整块被跳过 —— 等于 v1.30.3 加的那套防护全部失效。
        #
        #   这里补两刀，都可关（ASMR_NO_TAIL_FILTER=1）：
        #     ① 结尾套话黑名单：这些句子在 ASMR 里绝不会真说，命中即丢。
        #     ② 同句刷屏：同一句在【间隔 >10 秒】的地方出现第 3 次 → 丢掉。
        #        真台词（「喜欢」「老师」）是连续出现的，间隔很短，不会命中。
        _TAIL_HALLUC = (
            "感谢您的视听", "感谢您的收看", "感谢您的观看", "感谢您的收听",
            "感谢收看", "感谢观看", "感谢收听", "谢谢观看", "谢谢收看",
            "请订阅", "订阅频道", "订阅我的频道", "点赞订阅", "记得订阅",
            "字幕由", "字幕提供", "翻译：", "校对：", "时间轴：",
            "amara.org", "subtitles by", "thanks for watching",
            "ご視聴ありがとうございました", "チャンネル登録",
        )
        _NO_TAIL = os.environ.get("ASMR_NO_TAIL_FILTER", "").lower() in ("1", "on", "yes", "true")
        _TAIL_SEEN = {}

        # ★ v1.30.9：静音段幻觉的三个判据（见文件头注释）
        _NO_CONF = os.environ.get("ASMR_NO_CONF_FILTER", "").lower() in ("1", "on", "yes", "true")
        _CR_MAX = 2.4          # whisper 官方的 compression_ratio 幻觉阈值
        # ★ v1.40.6：avg_logprob 下限从 -1.05 放到 -2.5（等于基本关闭这条）。
        #
        #   原因：whisper 的 avg_logprob 是**窗口级**指标，不是段级。实测同一批
        #   相邻 5~7 段的 lp 完全同值（`-0.562` 连 7 段、`-0.505` 连 5 段），
        #   拿它判单条去留等于用整窗的置信度给每一句打分。
        #
        #   实测误杀（04 号 v9 那次）：
        #     `725.44-728.00 lp=-2.036 丢弃：爱的忍耐汁 从我们那里流出来的 纯白色的 淫靡的果汁`
        #   —— 这句话语义连贯、和上下文完全接得上，是真台词，只因为那 30 秒窗里
        #   有很重的舔耳音效把窗口均值拉低了。
        #
        #   「不许乱翻」这条约束已经由 stabilize() 的人声闸（Haas 独立复核）承担，
        #   那边是段级证据，不是窗口均值。保留这个变量的意义是：真要激进过滤时
        #   可以 ASMR_LP_MIN 覆盖回去。
        _LP_MIN = float(os.environ.get("ASMR_LP_MIN", "-2.5"))
        _prev_zh = ""          # 上一条中文（判「后一条是前一条的子串」）
        _prev_dur = 0.0
        # ★ v1.40.8 流水线并行：whisper 每吐出一条 segment，立刻把那段音频交给
        #   Haas（CPU）复核，whisper（GPU）继续解码，两边完全重叠。
        #   之前是 whisper 全跑完才进 stabilize() 里并行跑 Haas，
        #   2.1 小时素材实测第 4 步 1113 秒，其中 Haas 那段时间 CPU 满载而 GPU 空转。
        _hear = None
        _tap = None
        _tap_done = None
        if os.environ.get("ASMR_SPEECH_GATE", "").strip() != "0":
            try:
                from asr_engine import load_engine as _le
                _hge, _hgn = _le()
                if _hge is not None:
                    def _hear(_p, _e=_hge):
                        # 返回整个 dict（含 conf），人声闸用 conf 判「弱证据」
                        return _e.transcribe_ex(_p)
                    # ★ v1.40.9 修：这里原来写 whisper_split._auto_workers()，
                    #   但整个文件只做过 `from whisper_split import xxx` 这种
                    #   **局部名字**导入 —— 模块名 whisper_split 从来没绑进
                    #   本文件的命名空间，于是这里必然抛
                    #     NameError: name 'whisper_split' is not defined
                    #   被下面的 except 吞掉后打印「[流水线] 未启用」，
                    #   整条流水线并行静默失效（退回「whisper 全跑完再串行
                    #   调 Haas」）。实测 80 任务第 2 个文件跑到第 4 步才暴露
                    #   （m28060 截图）。改成就地导入模块本身。
                    import whisper_split as _ws
                    from whisper_split import open_seg_tap as _ost
                    _tap, _tap_done = _ost(
                        audio_path, _hear,
                        workers=(int(os.environ.get("ASMR_TAP_WORKERS", "") or 0) or _ws._auto_workers()))
                    print("  [流水线] Haas 复核与 whisper 解码并行启动", flush=True)
            except Exception as _e:
                print(f"  [流水线] 未启用（{type(_e).__name__}: {_e}）")
                _tap, _tap_done = None, None
        for segment in segments:
            _seg_i += 1
            # C1 结构化进度：按解码窗口算，映射到全局（跨文件不倒退）
            if _PJ_ENABLED:
                try:
                    if _clips:
                        import bisect as _pjb
                        _pjidx = _pjb.bisect_right(_pj_starts, float(segment.end))
                        _pjd = max(0, min(len(_clips), _pjidx))
                        _pjt = len(_clips)
                        _pjfrac = (_pjd / _pjt) if _pjt else 0.0
                        _pjmsg = f"{Path(audio_path).name} {_pjd}/{_pjt}段"
                    else:
                        _pjdt = float(getattr(_ti, "duration", 0.0) or 0.0)
                        _pjfrac = min(0.95, float(segment.end) / _pjdt) if _pjdt > 0 else 0.0
                        _pjmsg = f"{Path(audio_path).name} 识别中"
                    _pj("d", _task_idx, _total_tasks, _pjmsg,
                        pct=((_task_idx - 1) + _pjfrac) / max(1, _total_tasks) * 100.0)
                except Exception:
                    pass
            if _seg_i % _DIAG_PROGRESS_EVERY == 1:
                _diag(f"  推理中 第 {_seg_i} 段  t={segment.start:.1f}s  "
                      f"提交可用 {_mem_now()[1]:.1f} GB  显存 {_vram_now()}")
            # ★ 状态行：每 10 条字幕一次
            if _probe is not None and _seg_i % 10 == 1:
                _st = _probe.poll()
                _el = time.time() - _st0
                # ★ 进度口径（踩过一次坑）：
                #   segments 是 whisper 输出的【字幕条数】，_clips 是输入的
                #   【解码窗口数】—— 一个窗口可能出多条字幕，两者不是一回事。
                #   之前拿 _seg_i 去比 len(_clips)，跑出「21/17 段（124%）」。
                #   现在按【音频时间轴】算进度：已处理到第几秒 / 总时长，
                #   这个口径对 clip 模式和整段模式都成立。
                _seg_txt = ""
                try:
                    # ★ 进度按【解码窗口】算（用户指出音频时间轴口径不对）：
                    #   时间轴口径的毛病：音频末尾常有几十秒静音，字幕到不了
                    #   那么远 → 进度永远卡在 90% 多、看着像死循环。
                    #   段口径才反映真实工作量：whisper 是一个窗口一个窗口
                    #   解的，处理完第 k 个窗口就是 k/N。
                    #
                    #   映射：whisper 输出的 segment.end 落在哪个 clip 区间，
                    #   就说明已推进到那个窗口。用 bisect 二分，每个 segment
                    #   只花 log(N)，开销可忽略。
                    import bisect as _bis
                    if _clips:
                        _starts = [_ca for _ca, _cb in _clips]
                        _idx = _bis.bisect_right(_starts, float(segment.end))
                        _done = max(0, min(len(_clips), _idx))
                        _tot = len(_clips)
                        if _tot > 0:
                            _pct = _done / _tot * 100.0
                            _rate = _done / _el * 60.0 if _el > 0 else 0.0
                            _left = ((_tot - _done) / _rate) if _rate > 0 else 0
                            _seg_txt = (f"识别 {_done}/{_tot} 段"
                                        f"（{_pct:.0f}%）"
                                        f" · {_rate:.1f} 段/分"
                                        f" · 剩约 {_left:.0f} 分")
                    else:
                        # ★ v1.30.9：novad 模式下没有解码窗口可数，改按音频时间轴。
                        #   封顶 95% —— 音频末尾常有几十秒静音，字幕到不了那么远，
                        #   不封顶就会永远停在 99%（v1.30.3 修过一次同样的毛病，
                        #   当时给兼容模式换成「按语音段算」，这里没有段边界可用）。
                        _dur_tot = float(getattr(_ti, "duration", 0.0) or 0.0)
                        if _dur_tot > 0.0:
                            _pct = min(95.0, float(segment.end) / _dur_tot * 100.0)
                            _done = int(float(segment.end))
                            _tot = int(_dur_tot)
                            _rate = _done / _el * 60.0 if _el > 0 else 0.0
                            _left = ((_tot - _done) / _rate) if _rate > 0 else 0.0
                            _seg_txt = (f"识别 {_done}/{_tot} 秒"
                                        f"（{_pct:.0f}%）"
                                        f" · 剩约 {_left:.0f} 分")
                except Exception:
                    pass
                _parts = [p for p in (_seg_txt, _st) if p]
                # 吞吐：whisper 没有 tok/s，用音频处理倍速（x 实时）
                if _el > 0 and segment.end > 0:
                    _parts.append(f"{segment.end / _el:.1f}x 实时")
                print(f"  [状态] {' · '.join(_parts)}", flush=True)
                # ★ v1.30.9：把状态行 / 段进度送给界面。
                #
                #   用户 2026-11-26 反馈「状态与进度那行不见了」：查 v1.30.3 的
                #   源码，`emit("stat"/"segs")` 只写在 light_translate.py（兼容
                #   模式），d_语音识别.py（全量/精简）从来没发过这两个事件 ——
                #   Rust 侧 pipeline.rs 的解析是现成的，但收不到就永远空着，
                #   界面上「当前动作」下面那一行一直是空的。
                #   这里补上，两条通道都用（segs 必须独立，否则被 sub 刷掉）。
                if _st:
                    emit("stat", _st)
                if _seg_txt:
                    try:
                        emit("segs", int(_done), int(_tot),
                             round(_rate, 2), int(_left))
                    except Exception:
                        pass
            text = segment.text.strip()
            if not text:
                continue
            _a, _b = float(segment.start), float(segment.end)

            # ★ v1.28.9：拦截「短窗口里的长幻觉」。
            #
            #   实测（03 号文件，78.31s）：VAD 只判出 0.39 秒语音（78.31~78.70），
            #   下一个语音段要到 91.88s 才开始，中间 13 秒是纯静音。
            #   whisper 却输出 78.31 -> 83.57、92 个字：
            #     「随时都可以射在里面哦 随时都可以 随时允许你射在里面
            #       随时都可以 随时都可以 把精液射在我的手手上 把蛋蛋汁涂满 …」
            #   这种重复排比是幻觉的典型特征 —— 真实语速根本容纳不下。
            #
            #   两道拦截：
            #     ① 时间夹到所属解码窗口内（向上留 0.6 秒缓冲，解码器确实会
            #        略微越过 clip 边界，实测正常条目超出 0.5~1.2 秒）。
            #     ② 字数超过「真实语音时长 × 语速上限」就丢弃。
            #
            #   ★ 注意②用的是【VAD 真实语音时长】，不是窗口时长。
            #   窗口在短段两侧补过上下文（short_pad），按窗口算会放宽上限，
            #   等于让幻觉又溜过去。这里取本条实际覆盖到的 VAD 语音总量。
            #   中文口语实测中位 3.5 字/秒，取 9.0 作为硬上限，
            #   正常条目碰不到，只拦「5 秒塞 92 字」这种。
            if _use_clip and _clip_flat:
                _win = None
                for _i in range(0, len(_clip_flat) - 1, 2):
                    if abs(_clip_flat[_i] - _a) < 0.4:
                        _win = (_clip_flat[_i], _clip_flat[_i + 1])
                        break
                if _win is not None:
                    # 本条覆盖的真实语音时长
                    _speech_len = 0.0
                    for _vs in vad_subs:
                        _va, _vb = float(_vs[0]), float(_vs[1])
                        _ov = min(_b, _vb) - max(_a, _va)
                        if _ov > 0:
                            _speech_len += _ov
                    if _speech_len <= 0:
                        _speech_len = _win[1] - _win[0]
                    _n = len(_re.sub(r"[^\u4e00-\u9fff]", "", text))
                    # ★ 阈值要同时满足「绝对字数多」和「语速离谱」，缺一不可：
                    #   · 只卡语速会误杀真短句 —— 实测 38.56s 处 VAD 判 0.37 秒，
                    #     whisper 出「呵呵」2 个字（5.4 字/秒，完全正常），
                    #     但按 9.0 字/秒的硬线算，「呵呵」是 5.4<9 不该拦；
                    #     17 个字的幻觉才是 45.8 字/秒，由「≥8 字」这一条一起卡住。
                    #   · 只卡字数会误杀长句 —— 15 秒说 30 个字很正常。
                    #   所以：字数 ≥ 8 且 语速 > 12 字/秒，才判定为幻觉。
                    #   真实的短促叫喊（「再来一次 再来一次」之类）字数也够，
                    #   但它的语速不会超过 12 —— 因为 VAD 判定的语音时长会跟着变长。
                    if _n >= 8 and _n / max(0.25, _speech_len) > 12.0:
                        print(f"  [幻觉拦截] {_a:.2f}->{_b:.2f} 真实语音 {_speech_len:.2f}s "
                              f"却识别出 {_n} 字（{_n/_speech_len:.1f} 字/秒），"
                              f"丢弃：{text[:40]}…")
                        continue

                    # ★ v1.29：短条过滤 ——「完」「结束」「再见」这类假字幕。
                    #
                    #   实测（04 号文件）：一条「完」显示 1.00 秒，但 pyannote VAD
                    #   判定那里真实语音只有 0.43 秒（43% 覆盖）。同文件里 22 条
                    #   短于 1.2 秒的字幕，真实语音普遍只有 0.3~0.5 秒：
                    #     2.39s  0.42s →「结束」
                    #    81.08s  0.34s →「结束」
                    #   165.64s  0.32s →「结束」
                    #   197.86s  0.35s →「再见」
                    #   201.76s  0.43s →「完」
                    #   856.22s  0.32s →「结束」
                    #
                    #   0.3~0.4 秒的音频装不下一个完整词，whisper 在这么短的窗口里
                    #   把 ASMR 的唇齿音、气声、轻舔声这些【音效】解读成了音节。
                    #   这类字幕纯属噪声，会打断观看节奏。
                    #
                    #   ★ 判据必须两头卡，否则会误杀真实的短促应答：
                    #     · 真实语音 < 0.45 秒（物理上装不下一个词）
                    #     · 且输出 ≥ 2 个中文字（排除「诶」「啊」这类单字语气词 ——
                    #       它们本来就短，是真实内容）
                    #   实测对照组：452.29s 那条「我这边会更加卖力...」真实语音
                    #   0.95 秒，不受影响；「诶？」「好」这类单字也都能留下。
                    #
                    # ★ v1.29 补充：单字的「完」也要拦，但不能一刀切按单字拦。
                    #   实测 04 号文件里最后一轮仍有几条漏网，它们的真实语音时长
                    #   和真实语气词几乎一样，光靠时长区分不了：
                    #     165.64s  VAD 0.32s →「完」     ← 该拦
                    #     201.76s  VAD 0.44s →「完」     ← 该拦
                    #     103.37s  VAD 1.35s →「完」     ← 真实短句，保留
                    #       5.84s  VAD 0.40s →「哇」     ← 真实语气词，保留
                    #      42.76s  VAD 0.51s →「呵呵」   ← 真实语气词，保留
                    #   区别在【词义】：完成/结束类词在 ASMR 里多半是「終わり」
                    #   之类的音效被误读；「哇/呵呵/唉/好/诶」是真的短促反应。
                    #   所以补一张完成类词表，只在时长也极短时才按它拦。
                    END_WORDS = (
                        "完", "完毕", "结束", "完了", "完蛋", "再见", "拜拜",
                        "完成", "到此为止", "时间到",
                    )
                    _is_end_word = text.strip().rstrip("。！？.!?").strip() in END_WORDS
                    if _speech_len < 0.45 and (_n >= 2 or _is_end_word):
                        print(f"  [短条过滤] {_a:.2f}->{_b:.2f} 真实语音仅 {_speech_len:.2f}s，"
                              f"疑似音效误识，丢弃：{text}")
                        continue
                    _b = min(_b, _win[1] + 0.6)

            # ★ v1.30.7：initial_prompt 泄漏过滤（只对全量/精简模式有意义）。
            #
            #   关掉 VAD 之后 whisper 少了「这一窗里确实有人声」的约束，
            #   偶尔会把 initial_prompt 的原文当成音频内容吐出来。实测
            #   v1 素材（強制發情催眠）第 0 段就是：
            #     0.00-1.00 日语化 句子短促化语用肉棒 舒服 去了 保留
            #   那是 _INITIAL_PROMPT 里的词被重排了。
            #
            #   判据：prompt 独有的说法（口语化/句子短促/保留语气词/
            #   以下是日语成人向）出现任一，且同时含 肉棒/小穴/术语——
            #   正常译文里这几个词不会这样凑在一起（实测 8 条冒烟里
            #   正常台词命中 0 次，泄漏段命中 1 次）。
            _LEAK_KEYS = ("口语化", "句子短促", "保留语气词", "以下是日语成人向")
            _leak_hit = sum(1 for w in _LEAK_KEYS if w in text)
            if _leak_hit >= 1 and ("肉棒" in text or "小穴" in text or "术语" in text):
                print(f"  [prompt泄漏] {_a:.2f}->{_b:.2f} 丢弃：{text[:40]}", flush=True)
                continue

            # ★ v1.30.9：结尾套话 + 同句刷屏（见循环前的长注释）
            if not _NO_TAIL:
                _tl = text.strip().replace(" ", "").replace("，", "").replace(",", "")
                _hit_tail = next((w for w in _TAIL_HALLUC if w in _tl), None)
                if _hit_tail is not None:
                    print(f"  [结尾套话] {_a:.2f}->{_b:.2f} 丢弃：{text[:40]}", flush=True)
                    continue
                _prev = _TAIL_SEEN.get(_tl)
                if _prev is None:
                    _TAIL_SEEN[_tl] = [_a]
                else:
                    # 只有「间隔 >10 秒」才算刷屏；紧挨着的重复是真实台词
                    if _a - _prev[-1] > 10.0:
                        _prev.append(_a)
                        if len(_prev) >= 3:
                            print(f"  [同句刷屏] {_a:.2f}->{_b:.2f} 第 {len(_prev)} 次"
                                  f"（间隔 {_a-_prev[-2]:.1f}s），丢弃：{text[:40]}", flush=True)
                            continue
                    else:
                        _prev[-1] = _a

            # ★ v1.30.9：静音段幻觉拦截（三个判据）
            if not _NO_CONF:
                _cr = float(getattr(segment, "compression_ratio", 0.0) or 0.0)
                _lp = float(getattr(segment, "avg_logprob", 0.0) or 0.0)
                if _cr > _CR_MAX:
                    print(f"  [压缩比幻觉] {_a:.2f}->{_b:.2f} cr={_cr:.2f} 丢弃：{text[:40]}", flush=True)
                    continue
                if _lp < _LP_MIN:
                    print(f"  [低置信度] {_a:.2f}->{_b:.2f} lp={_lp:.3f} 丢弃：{text[:40]}", flush=True)
                    continue
                # 后一条是前一条的子串（重复输出）—— 与间隔无关
                _cz = text.strip().replace(" ", "").replace("，", "").replace(",", "")
                if (len(_cz) >= 4 and len(_prev_zh) >= 4
                        and _prev_dur >= 5.0 and _cz in _prev_zh):
                    print(f"  [重复输出] {_a:.2f}->{_b:.2f} 是上一条的子串，丢弃：{text[:40]}", flush=True)
                    continue
                _prev_zh = _cz
                _prev_dur = _b - _a

            _add = [(_a, _b, text)]
            if _WORD_SPLIT:
                _ws = _seg_words(segment)
                if len(_ws) >= 2:
                    _sp = _word_split_rows(_ws, _a, _b)
                    if _sp:
                        _add = _sp
            for (_ra, _rb, _rt) in _add:
                raw_rows.append((_ra, _rb, _rt))
                print(f"[{_ra:.2f}s -> {_rb:.2f}s]: {_rt}")
            # ★ v1.30.9：实时预览用 `subraw` —— 这是 whisper 的【原始顺序】，
            #   后面还有 merge_segments + enforce_timeline 会重排，所以界面上
            #   会出现时间戳倒退。Rust 侧会加「识别中，顺序可能乱」的标记，
            #   定稿后再用 `sub` 重填一遍（见 write_srt 之前）。
                emit("subraw", f"{_ra:.2f}", f"{_rb:.2f}", _rt)
                if _tap is not None:
                    _tap(_ra, _rb)
            # ★ v1.30.9：emit("sub") 不在这里发。
            #
            #   这里是 whisper 的【原始输出顺序】，后面还有 merge_segments
            #   （去重合并）和 enforce_timeline（sorted by start —— whisper
            #   偶尔吐倒退时间戳，那个函数就是为它写的）。
            #
            #   在这里发事件的结果是：**写出来的 SRT 是对的，但实时预览
            #   里时间戳乱跳**（实测 m21294：746s 之后跟着 27s、49s）。
            #   改到 asr_rows 定稿之后统一发，见 write_srt 之前那段。

        # ★ v1.28.8：clip_timestamps 模式下，segment 的 start/end 就是该解码
        #   窗口的真实语音区间，【不需要也不该】再做事后收缩/补长。
        #
        #   为什么必须跳过：_cap_row_end 里有一条「end 偏早就补到 VAD 段尾，
        #   最多补 5 秒」的规则。那是为【旧方案】准备的 —— 旧方案把多个 VAD 段
        #   拼进一个 30 秒窗口，segment.end 被映射得很不可靠，才需要拿 VAD 段尾
        #   来兜。换成 clip 方案后 segment.end 已经准了，这条规则反而把每条
        #   的 end 往后撑 5 秒。
        #
        #   实测（02 号文件）：跳过前 121 条里有 26 处重叠、其中 23 处重叠 >2 秒，
        #   而重叠量恰好集中在 5.00 秒 —— 正是这里的 5.0 秒补长造成的。
        #   边界情况（起点重复、极短窗口）只做最小修正，不做时长猜测。
        asr_rows = []
        for i, (a, b, t) in enumerate(raw_rows):
            if _use_clip:
                nb = b
                # 解码窗口之间天然不重叠；这里只保证时长下限，避免一闪而过。
                if i + 1 < len(raw_rows):
                    nxt = raw_rows[i + 1][0]
                    if nxt > a:
                        # 允许最多重叠 0.6 秒（后一条覆盖前一条），与 srt.rs 一致
                        nb = min(nb, nxt + 0.6)
                        nb = (nb if _WORD_SPLIT else max(nb, min(a + 1.2, nxt)))
                if nb <= a:
                    nb = a + 0.8
                asr_rows.append((a, nb, t))
                continue
            nb = (b if _WORD_SPLIT else _cap_row_end(a, b, t, vad_subs))
            if i + 1 < len(raw_rows):
                nxt = raw_rows[i + 1][0]
                if nxt > a:
                    # ★ v1.28.3：原来这里无条件 nb = min(nb, nxt) —— 只要
                    #   whisper 把下一句的 start 判早了，上一句就被硬切到那里，
                    #   即使 VAD 明确说这句话还在说 → 用户听到「话没说完字幕
                    #   就消失」。现在改成：只有当 VAD 也认为语音在 nxt 之前
                    #   就结束时才截断；否则允许本条多挂一会儿（最多盖到真实
                    #   语音尾），重叠部分由播放器用后一条覆盖，不影响阅读。
                    _tail = _speech_tail(a, vad_subs)
                    _limit = nxt if (_tail is None or _tail <= nxt + 0.15) else min(_tail, a + 20.0)
                    nb = min(nb, _limit)
                    nb = (nb if _WORD_SPLIT else max(nb, min(a + 1.2, nxt)))   # ★ v1.28.4：最少显示 1.2 秒（原 0.5）
            if nb <= a:
                nb = a + 0.8
            asr_rows.append((a, nb, t))

        _diag(f"✓ segments 遍历完成  共 {_seg_i} 段  提交可用 {_mem_now()[1]:.1f} GB")
        _shrunk = sum(1 for r0, r1 in zip(raw_rows, asr_rows) if r1[1] < r0[1] - 0.01)
        _before = sum(b - a for a, b, _t in raw_rows)
        _after = sum(b - a for a, b, _t in asr_rows)
        if _use_clip:
            print(f"  [时间轴] 解码窗口模式：{len(asr_rows)} 条，总时长 {_after:.0f}s"
                  f"（未做事后收缩）")
        else:
            print(f"  [时间轴] 收缩 {_shrunk}/{len(asr_rows)} 条字幕的结束时间"
                  f"（总时长 {_before:.0f}s → {_after:.0f}s）")

        # ★ v1.30.3：去重复 + 时间轴修正（移植自 ChickenRice 引擎，MIT）。
        #
        #   whisper 有两个经典毛病：
        #     1) 跨段重复：同一句在相邻段重复输出（尤其长静音后）
        #     2) 时间轴重叠/倒退：播放器会闪跳
        #   做法（与原实现一致）：只在间隔 ≤2s 且合并后 ≤20s 时，
        #   按【文本前后缀包含】合并 —— 单纯相邻不合并，否则会把两句
        #   正常的话粘成一句。
        #   ASMR_NO_MERGE=1 可关闭（对比排查用）。
        if os.environ.get("ASMR_NO_MERGE", "").strip() != "1" and asr_rows:
            try:
                from whisper_split import (Segment, merge_segments,
                                           enforce_timeline)
                _segs = [Segment(float(a), float(b), t)
                         for a, b, t in asr_rows]
                _n0 = len(_segs)
                _segs = merge_segments(_segs, max_gap=2.0,
                                       max_duration=20.0)
                _segs = enforce_timeline(_segs)
                if len(_segs) != _n0:
                    print(f"  [去重] 合并重复段：{_n0} → {len(_segs)} 条")
                asr_rows = [(s.start, s.end, s.text) for s in _segs]
            except Exception as _e:
                print(f"  [去重] 跳过（{type(_e).__name__}: {_e}）")

        # ★ v1.40.1：稳定化 —— 四道过滤收成一个总入口。
        #
        #   顺序与理由见 whisper_split.stabilize()：
        #     ① 折叠单条内部的极限重复（小穴 高潮 高潮…×54）
        #     ② 丢纯数字/符号（whisper 的倒计时幻觉 10 9 8 … 0）
        #     ③ 丢纯拟声行 + 「约N秒的X」元描述
        #     ④ 人声闸 —— 换 Haas-ja 再听一遍（最慢，放最后）
        #
        #   每一步都能用 ASMR_NO_*、ASMR_SPEECH_GATE=0 单独关掉。
        #
        #   低置信标记：_hear 在这里建，因为它只有人声闸用；
        #   把它传给 stabilize 的 lowconf 参数，就能收到
        #   「留但可疑」的段，落盘给校对界面标橙。
        _lowconf = []
        # ★ v1.40.8：_hear / _tap 已经在 segment 循环之前建好了（流水线并行），
        #   这里不再重复加载引擎。_hcache 走 _tap_done()，没启用的机器拿到的是空 dict。
        _hfut = {}
        if _tap_done is not None:
            try:
                _hfut = _tap_done()
                print(f"  [流水线] Haas 复核完成 %d 段" % len(_hfut), flush=True)
            except Exception as _e:
                print(f"  [流水线] 收尾失败（{type(_e).__name__}: {_e}）")
                _hfut = {}

        if asr_rows:
            try:
                from whisper_split import stabilize
                # ★ v1.40.9：把「复核字幕」这个子阶段的进度报给界面。
                #
                #   第 4 步在 whisper 解码完之后还有一段活儿：拿 Haas-ja 把
                #   可疑段再听一遍（1147 秒素材约 35 秒，2.1 小时素材约 2 分钟）。
                #   这段时间 tqdm 已满格、但进程还没退，界面上什么都不动，
                #   用户以为卡死（实测 m28054：卡片停在 100%、一个字不变）。
                #   所以单独发一类事件，界面显示「复核字幕 x/N」，和 tqdm 的
                #   「语音识别」区分开。
                #
                #   节流：Haas 预取每 5 段、逐条判每 10 段才发一条，避免刷屏。
                #
                #   ★ 两轮计数怎么合成一条单调曲线（实测踩过两次）：
                #   prefetch 数「并行跑了几段 Haas 候选」，scan 数「逐条判到
                #   第几条字幕」—— 两个分母都不一样（91 段 vs 94 条）。
                #
                #   踩坑①：照实报 → 界面看到 91/101 → 10/101 的**倒退**，
                #          比数字不动更像出错。
                #   踩坑②：加单调保护但是共用一个游标 → scan 轮的
                #          10~90 全被 91 挡掉，于是界面卡在「91/101」整整
                #          34.9 秒（实测这一轮就是），然后直接跳到 done。
                #          **等于把「不动」挪了个位置，没解决问题。**
                #
                #   正解：把两轮映射到同一条 0~100% 上，各占一段权重。
                #   prefetch 是耗时的主体（8 线程跑完所有 Haas 调用），
                #   给它 0~90%；scan 是纯 Python 判据、几乎不耗时，
                #   给它最后 10%（有未命中缓存的段才会在这里同步调 Haas）。
                #   这样无论哪一轮，报出来的百分比都单调、且一直在动。
                _check_total = len(asr_rows)
                _sent = {"n": 0}

                def _on_check(_phase, _done, _tot, _tot0=_check_total):
                    if _phase == "start":
                        print("  [复核] 开始复核已产生的字幕：用 Haas-ja 再听一遍"
                              "可疑段（本步最慢的一段）", flush=True)
                        emit("check", 0, _tot0, "start")
                        _sent["n"] = 0
                        return
                    if _phase == "done":
                        emit("check", _tot0, _tot0, "done")
                        return
                    # 把两轮各自的 (done/total) 折算成统一的占比，再乘回 _tot0，
                    # 这样界面的分母永远是「字幕条数」，不用改解析。
                    _r = (float(_done) / _tot) if _tot else 0.0
                    _r = max(0.0, min(1.0, _r))
                    if _phase == "prefetch":
                        _frac = 0.9 * _r
                    else:                      # scan
                        _frac = 0.9 + 0.1 * _r
                    _d = int(round(_frac * _tot0))
                    _d = min(_d, _tot0)
                    if _d <= _sent["n"]:
                        return
                    _sent["n"] = _d
                    emit("check", _d, _tot0, _phase)

                # ★ v1.40.5：人声闸优先走 encoder 分类头（model/voice_head.npz）。
                #   拿不到 CT2 模型或权重的机器自动退回 _hear（Haas）。
                _hm, _hp = None, None
                if os.environ.get("ASMR_SPEECH_GATE", "").strip() != "2":
                    try:
                        _hm = model    # faster_whisper.WhisperModel（fe 在它身上，encode 在 .model 上）
                        _hp = os.path.join(str(config["path"]["model"]), "voice_head.npz")
                        if not os.path.isfile(_hp):
                            _hm, _hp = None, None
                    except Exception:
                        _hm, _hp = None, None
                asr_rows, _st = stabilize(asr_rows,
                                          audio_path,
                                          _hear, lowconf=_lowconf,
                                          head_model=_hm, head_path=_hp,
                                          head_th=float(os.environ.get("ASMR_HEAD_TH", "0.30")),
                                          hfut=_hfut,
                                          on_progress=_on_check)
            except Exception as _e:
                print(f"  [稳定化] 跳过（{type(_e).__name__}: {_e}）")

        # ★ v1.40.9：全量/精简模式也要读 fixes.txt（术语后处理表）。
        #
        #   fixex.txt 的说明书写着「三个模式都会读它」，但实际只有兼容模式
        #   接上了（light_translate.py:1119 的 apply_fixes）。全量模式的
        #   第 4 步从头到尾没有 import terms_fix —— 于是在 fixes.txt 里加
        #   词条对全量模式【完全不生效】，用户加了也没反应。
        #
        #   实测现场（m28060）：whisper 把「キス」原样吐成英文 kiss，
        #   字幕里出现 `kiss太不自觉了`。这类「日语外来语没翻」的问题
        #   正是 fixes.txt 的用途，但表读不到，用户无从修。
        #
        #   顺序：放在 stabilize 之后、写盘之前 —— 此时文本已定稿，
        #   替换结果就是最终字幕；放前面会被后续的拆行/折叠判据再处理一遍
        #   （判据看的是 CJK 字数，英文词替换成中文会改变字数）。
        if asr_rows:
            try:
                from terms_fix import load_fixes, apply_fixes
                _fx = load_fixes(raw_stem)
                if _fx:
                    _n_fx = 0
                    _rows2 = []
                    for (_fa, _fb, _ft) in asr_rows:
                        _t2 = apply_fixes(_ft, _fx)
                        if _t2 != _ft:
                            _n_fx += 1
                        _rows2.append((_fa, _fb, _t2))
                    asr_rows = _rows2
                    if _n_fx:
                        print(f"  [术语] fixes.txt 修正 {_n_fx} 条字幕", flush=True)
            except Exception as _e:
                print(f"  [术语] 跳过（{type(_e).__name__}: {_e}）")

        # ★ 2026-12-10：碎片行合并后处理（ASMR_SHORT_MERGE 开关，默认开；设 0 关闭）。
        #   把 ≤1 字的碎片行并入相邻正常行，压低「是 / 不 / 嗯」这类碎字幕；
        #   只并 gap<=0.6s 的邻行，不跨长静音、不超 24 字、保持单调不重叠。
        if os.environ.get("ASMR_SHORT_MERGE", "1").strip() != "0" and asr_rows:
            try:
                from short_merge import merge_short_rows
                _m_in = [{"start": float(_sa), "end": float(_sb), "zh": _st}
                         for _sa, _sb, _st in asr_rows]
                _m_out, _m_st = merge_short_rows(_m_in)
                asr_rows = [(_r["start"], _r["end"], _r["zh"]) for _r in _m_out]
                print(f"  [碎片合并] 合并 {_m_st['merged']} 行，"
                      f"≤1字 {_m_st['short_before']}→{_m_st['short_after']}")
            except Exception as _e:
                print(f"  [碎片合并] 跳过（{type(_e).__name__}: {_e}）")

        # ★ v1.30.9：定稿之后再发预览事件。
        #
        #   此时 asr_rows 已经过 merge_segments（去重合并）+ enforce_timeline
        #   （按 start 排序）+ collapse_rows（折叠/丢弃幻觉），与写进 SRT 的
        #   内容**完全一致**。在循环里发的话是 whisper 的原始顺序，会出现
        #   「746s 后面跟着 27s」这种倒退（实测 m21294）。
        # ★ v1.30.9：定稿后重排。
        #
        #   识别过程中 `print` 出的那批是 whisper 的【原始顺序】，界面上
        #   时间戳会倒退（实测 m21294：746s 后面跟着 27s、49s）。
        #   asr_rows 到这里已经过 merge_segments + enforce_timeline（排序）
        #   + collapse_rows，与写进 SRT 的内容完全一致。
        #
        #   先用一行哨兵让界面清空，再按同样格式重印一遍让它重新解析。
        print("__PF_CLEAR__", flush=True)
        for _ea, _eb, _et in asr_rows:
            print(f"[{float(_ea):.2f}s -> {float(_eb):.2f}s]: {_et}", flush=True)
            emit("sub", f"{float(_ea):.2f}", f"{float(_eb):.2f}", _et)

        # 一次性写盘（不要放在循环里逐条写）
        # ★ v1.40.1：低置信行时间戳落盘，供校对界面标橙。
        #   写在 2vad（会话内目录，正常跑完不清），与兼容模式的日文原文同级。
        #   用户关掉程序或开新任务时随中间产物一起清，不留垃圾。
        try:
            import json as _json
            _lc_path = os.path.join(os.path.dirname(config["path"]["asr"]), "2vad",
                                    f"{raw_stem}.lowconf.json")
            os.makedirs(os.path.dirname(_lc_path), exist_ok=True)
            _json.dump([{"start": round(float(a), 3), "end": round(float(b), 3),
                         "text": c, "heard": (d or "")}
                        for (a, b, c, d) in _lowconf],
                       open(_lc_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            if _lowconf:
                print(f"  [低置信] 标记 {len(_lowconf)} 段，供校对界面提示")
        except Exception as _e:
            print(f"  [低置信] 写入跳过（{type(_e).__name__}: {_e}）")

        write_srt(asr_log_path, asr_rows)
        _diag(f"✓ 字幕已写盘 {asr_log_path}")

    print(f"处理完成，保存至: {asr_log_path}")
    _pj("d", _task_idx, _total_tasks, "完成",
        pct=_task_idx / max(1, _total_tasks) * 100.0)

emit("stage", "done", 4)
_pj("d", _total_tasks, _total_tasks, "全部完成", pct=100.0, force=True)
print("\n所有 ASR 任务处理完毕！")

# ★ v1.25.1：主动跳过 CUDA 析构，别让进程以 0xC0000409 退出。
#
#   实测（RTX 3060 Laptop 6GB，1 小时音频 / 410 段字幕）：字幕已经全部写完、
#   "处理完成，保存至 ..." 和 "所有 ASR 任务处理完毕！" 都打印了，然后
#   ctranslate2 在进程退出时销毁 CUDA context / cuBLAS handle 崩掉，退出码
#   -1073740791（0xC0000409 = STATUS_STACK_BUFFER_OVERRUN）。
#   业务早就做完了，崩的只是清理阶段 —— 但上游只按退出码判成败，会把这轮
#   判成失败，后面的字幕整理和"搬到视频旁边"整段跳过。
#
#   os._exit 不跑 atexit / finally、不析构 C++ 对象。对马上要结束的进程没有
#   代价（显存和句柄由内核回收）。必须先手动 flush：os._exit 不会替你刷缓冲，
#   否则最后几行日志会丢。
_diag("✓ 所有任务完成，准备 os._exit(0)")
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
