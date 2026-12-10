"""兼容模式 第2步：Silero VAD + 语音识别（全 CPU）。

输入：0pre\\*.flac / *.wav / *.mp3 / *.m4a
输出：2vad\\<名字>.json   [{start, end, text}, ...]

识别引擎见 asr_engine.py：默认 Haas-ja-v1.0（日语专用），
加载失败自动回退 SenseVoice，可用 ASMR_ASR_ENGINE 强制指定。

为什么不用 pyannote：兼容模式面向没有可用 CUDA 的机器，
pyannote 在 CPU 上很慢；Silero VAD 是 ONNX 小模型，毫秒级。

── 为什么还要「补扫」──
实测真实 ASMR 素材（300 秒），Silero VAD 默认阈值只把 11.9% 的音频
判为语音，把阈值降到 0.02（几乎失效）也只有 22.3%。S 音过重的 ASMR
讲解、耳语、拟声全部被当成噪音丢掉——而 Haas-ja 拿到的那 12% 几乎
全对。也就是说瓶颈在「喂给模型的音频太少」，不在模型本身。

所以这里改成两段式：
  1. VAD 主切段 —— 高置信语音，边界清楚，识别最准（主力）
  2. 漏段补扫   —— VAD 没覆盖的长空白里按 10 秒窗口补跑，捞回讲解词
补扫必然引入幻觉（纯环境音也会「听」出字），所以用模型自己返回的
ys_log_probs 算置信度过滤：实测幻觉「れる。」0.40、真台词 0.88、
真实拟声 0.77，门槛设 0.5 刚好滤掉幻觉保住拟声。
"""
import glob
import json
import os
import sys
import tempfile
import time
import tempfile
import unicodedata

# ★ v1.30.9：兼容模式第 2 步（语音转写）也要上报运行时状态。
#
#   用户反馈「兼容模式没有显示所用设备的情况」——查下来 `emit("segs")`
#   这一行有，但从来没发过 `emit("stat")`；而且段进度的打点是
#   `_done % 20 == 0`，22 段的素材要到第 20 段才有第一条，前面十几分钟
#   界面一片空白，看着像卡死。
#
#   设备判定：能跑通 nvidia-smi 就是独显（cuda），否则按核显（vulkan）
#   处理——StatusProbe 的 vulkan 分支会显示「核显 占用 + CPU 频率」，
#   正好对应兼容模式在 AMD/Intel 机器上的实际负载。
#   ★ v1.30.7：这里必须传 "cpu"，不能跟着 settings 的 device 走。
#
#   用户实测（5070 + AMD 核显）：选兼容模式时「进度」卡片显示
#   「GPU 2775/3090 MHz · 显存 3.5/11.9 GB」—— 那是 nvidia-smi 读的
#   RTX 5070，而兼容模式的 ASR 压根没在 5070 上跑。
#
#   原因：本步骤的识别引擎是 sherpa-onnx（asr_engine.py 里没有任何
#   provider 配置，默认就是 CPUExecutionProvider），Haas-ja 靠
#   num_threads 在 CPU 上跑。settings 里的 "device" 是给 torch 用的
#   （默认值就是 "cuda" if torch.cuda.is_available()），跟这里无关。
#
#   所以状态行显示 CPU 占用 / 频率才是真实的；翻译阶段（llama-server）
#   是另一支进程，它自己有 Vulkan 负载，那部分在 main 的 device_rx 里。
_ST2 = None
try:
    from status_probe import StatusProbe as _SP2
    _ST2 = _SP2(0, "cpu", os.getpid())
except Exception:
    _ST2 = None
# ★ 识别/VAD 的 CPU 线程数（v1.30.4 起可调，默认 4 = 旧行为）。
#   实测（H:\_asmr\_probe_asr\bench_cuda.py，Haas-ja encoder，8.6s 一段）：
#     1/2/4/8/16 线程 = 4122/1994/1260/872/2082 ms
#   → 4→8 线程白拿 1.45x，比走 CUDA EP（892 ms，1.29x）还快。
#   原因：这个 int8 模型 70% 的时间是 ConvInteger 卷积，而 CUDA EP 没有
#   int8 卷积 kernel（255 个 ConvInteger 全部回退 CPU），GPU 只能加速
#   22% 的 MatMulNBits，还要付 PCIe 拷贝成本。
#   默认按核数给：4 核及以下给 4（再高会互相抢核，16 线程实测反而更慢），
#   8 核机器给 4，16 核给 8。上层也可以直接用环境变量覆盖，
#   例如 ASMR_ASR_THREADS=8。
_ASR_THREADS = min(8, max(4, (os.cpu_count() or 4) // 2))
try:
    _env_thr = int(os.environ.get("ASMR_ASR_THREADS", "") or 0)
    if _env_thr > 0:
        _ASR_THREADS = max(1, min(16, _env_thr))
except Exception:
    pass

# ★ 绕过 torch 的一个重复注册 bug：
#   某些环境里 torchcodec 解码音频时会重新执行 torch._dynamo.package，
#   而 package.py 在模块级调 CacheArtifactFactory.register，
#   第二次注册同一个类型就抛 AssertionError（precompile already registered）。
#   这里把 register 包一层：同类型已注册时直接返回，不报错。
try:
    import torch  # noqa: F401
    from torch.compiler._cache import CacheArtifactFactory as _CAF

    _orig_register = _CAF.__dict__["register"].__func__

    def _safe_register(cls, artifact_cls):
        try:
            key = artifact_cls.type()
        except Exception:
            return _orig_register(cls, artifact_cls)
        if key in cls._artifact_types:
            return artifact_cls
        return _orig_register(cls, artifact_cls)

    _CAF.register = classmethod(_safe_register)
except Exception:
    pass

import soundfile as sf
from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

# 识别引擎（Haas-ja 优先，失败回退 SenseVoice）。详见 asr_engine.py。
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr_engine import load_engine
from events import emit

# ── 数据目录前缀 ──
#
# 0pre / 2vad / 3asr 都是【写】的。装进 Program Files 时程序目录不可写，
# Rust 侧会通过 ASMR_DATA_DIR 告诉我们该写到哪；不传时（命令行直跑）行为不变。
_DATA_DIR = os.environ.get("ASMR_DATA_DIR", "").strip()


def _p(name):
    return os.path.join(_DATA_DIR, name) if _DATA_DIR else name


PRE = _p("0pre")
VAD_DIR = _p("2vad")
MODEL = os.path.join("model", "SenseVoiceSmall")
EXTS = (".flac", ".wav", ".mp3", ".m4a", ".aac", ".ogg")

# ── P1-A 转录体检（2026-12-10）──
# 开关 ASMR_ASR_AUDIT，默认 1：按任务书要求默认开启。
#   · 只影响「是否写 lowconf 文件」与「复读是否重试一次」；
#     **不改变任何正常转写输出/切分结果**（split_phrase_rows 一行未动）。
#   · 体检计数与汇总打印始终执行（成本可忽略），便于事后核对。
# 产出：<3asr>/<音频名>.lowconf.txt，一行一条：窗口起止<tab>原因。
AUDIT = os.environ.get("ASMR_ASR_AUDIT", "1").strip().lower() not in (
    "0", "off", "no", "false")
# 结构化进度行 @@PJ@@（C1 开关，默认 1；只加输出，不改解析）。
PROGRESS_JSON = os.environ.get("ASMR_PROGRESS_JSON", "1").strip() not in (
    "0", "off", "no", "false")
AUDIT_DIR = _p("3asr")
AUDIT_STATS = {"empty": 0, "repeat": 0, "sparse": 0, "script": 0}

# ── 补扫参数（全部经真实素材实测调整，改动前请重跑 _haas_test） ──
VAD_PAD_SEC = 0.45      # VAD 段前后外扩，补回被边界切掉的音节（不重叠）
# ★ v1.30.3：单条字幕的最大时长。
#   ASMR-VAD 在长对话上会判出「连续语音」的超长段（实测最长 64 秒），
#   一句字幕持续 64 秒在播放器上等于一直不换行。12 秒是「一屏能读完、
#   又不至于切得太碎」的经验值（与 whisper 的 30s 窗口、字幕阅读速度都兼容）。
MAX_SEG_SEC = 12.0
# ★ P0（字幕短语级切分）开关：环境变量 ASMR_PHRASE_SPLIT，默认 0（关闭）。
#   关闭时完全保持旧的「一段一行」行为；只有显式开 =1、且当前引擎返回
#   durations（Haas-ja/TDT）时，才把识别结果按词级时间戳展开成短语多行。
#   SenseVoice 回退 / 无 durations 的引擎无论开关如何都保持一段一行。
PHRASE_SPLIT = os.environ.get("ASMR_PHRASE_SPLIT", "1").strip() == "1"
MIN_HOLE_SEC = 6.0      # 空白区间至少这么长才值得补扫
SCAN_WIN = 6.0          # 补扫窗口长度；10 秒太粗，时间戳误差会大到无法定位
SCAN_EDGE = 0.35        # 补扫窗口与 VAD 段边界保持的距离，避免重复识别
SCAN_MIN_SEC = 3.0      # 太短的补扫窗口没有意义
MIN_CONF = 0.50         # 补扫结果最低置信度
MIN_CONF_SHORT = 0.70   # 短文本（<=3 字）需要更高置信度，滤掉碎片
REPEAT_MIN = 3          # 同一句话在补扫里出现这么多次，判为固定幻觉

files = sorted(
    f for f in glob.glob(os.path.join(PRE, "*")) if f.lower().endswith(EXTS)
)
if not files:
    print(f"在 {PRE} 中没有找到音频文件")
    sys.exit(1)

print(f"兼容模式：{len(files)} 个音频")
print("加载 VAD + 语音识别模型 ...", flush=True)
t0 = time.time()

# ★ v1.30.3：ASMR 专用 VAD（约 500h 日文 ASMR 训练，标签含 whispered-speech）
#   替代原 Silero。实测数据见下面 segs 处的注释。
#   回退策略是【自动】的：模型缺失或加载异常 → 静默用回 Silero，
#   不让用户因为一个可选模型跑不起来。不提供环境变量开关。
vad = load_silero_vad(onnx=True)          # 兜底 + 回退路径用
asmr_vad = None
_vp = ""
for _name in ("vad_asmr_encdec.onnx", "asmr_vad.onnx", "model.onnx"):
    _cand = os.path.join("model", _name)
    if os.path.isfile(_cand):
        _vp = _cand
        break
if _vp:
    try:
        from asmr_vad import AsmrVad
        asmr_vad = AsmrVad(_vp, threads=_ASR_THREADS)
        print(f"  VAD: ASMR 专用（{os.path.basename(_vp)}，{_ASR_THREADS} 线程）", flush=True)
    except Exception as _e:
        print(f"  VAD: ASMR 加载失败（{type(_e).__name__}: {_e}），"
              f"自动回退 Silero", flush=True)
        asmr_vad = None
else:
    print("  VAD: 未找到 ASMR VAD，自动回退 Silero", flush=True)

# ★ v1.30.4：ASR 热词。
#
#   和翻译层共用同一批词表文件（`hotwords.txt` + `hotwords_<音频名>.txt`，
#   逗号分隔、# 注释），但喂给识别器的形态不同：这里是「一行一个词」。
#   一次任务里多个作品会合并成一份词表（识别器只建一次，按文件重建要 2 秒）。
#
#   为什么要单开这个开关：热词会把解码从 greedy 换成 modified_beam_search，
#   120 秒音频实测 13.4 s → 15.1~16.0 s（+12~19%）。所以只在词表里
#   真有词（用户主动填了人名）时才开；`ASMR_ASR_HOTWORDS=off` 可强制关闭。
def _load_hotwords(stems):
    """从词表文件里收集热词（去重、保序）。"""
    if os.environ.get("ASMR_ASR_HOTWORDS", "").lower() in ("off", "0", "no"):
        return []
    names = ["hotwords.txt"] + [f"hotwords_{s}.txt" for s in stems]
    terms = []
    for name in names:
        p = os.path.join(".", name)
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
                        if w and w not in terms:
                            terms.append(w)
        except OSError:
            pass
    return terms


_stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
_hw = _load_hotwords(_stems)
if _hw:
    print(f"  热词: {len(_hw)} 个（{'、'.join(_hw[:6])}"
          f"{'…' if len(_hw) > 6 else ''}）— 解码改用 beam search", flush=True)

# ★ 识别引擎：默认 Haas-ja（实测最准），失败自动降级。
#   具体策略和实测数据见 asr_engine.py 顶部注释。
asr, _engine_note = load_engine(num_threads=_ASR_THREADS, hotwords=_hw)
_HAS_EX = hasattr(asr, "transcribe_ex")
print(f"模型加载完成（{time.time() - t0:.1f}s）— {_engine_note}", flush=True)
if not _HAS_EX:
    print("  注意：该引擎不返回置信度，补扫结果不做幻觉过滤", flush=True)
if PHRASE_SPLIT:
    print("  短语级切分：已开启（ASMR_PHRASE_SPLIT=1）——"
          "仅 Haas(durations) 走短语多行，SenseVoice 回退保持一段一行",
          flush=True)

os.makedirs(VAD_DIR, exist_ok=True)
ok = 0
fail = 0
total = len(files)
t_start = time.time()


def _is_punct_token(tok):
    """判断一个 token 是否为「纯标点/空白」（如 ? ！ … 、 ））。

    · 空 token → True（并入前一项，不单独成行）
    · 「ー」是长音符，属于词内，不算标点
    · Unicode 类别 P*（标点）/ Z*（分隔符）才算；SM 系的 ～ 单独放行
    """
    s = str(tok).strip()
    if not s:
        return True
    for ch in s:
        if ch == "ー":
            return False
        cat = unicodedata.category(ch)
        if not (cat.startswith("P") or cat.startswith("Z") or ch in "～~"):
            return False
    return True


def _parse_byte_token(tok):
    """Haas 的 tokens.txt 含 256 个 <0xNN> 字节回退 token。

    返回该 token 表示的字节值（0-255）；不是 <0xNN> 形式返回 None。
    """
    s = str(tok)
    if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
        try:
            return int(s[3:5], 16)
        except ValueError:
            return None
    return None


def _tokens_to_units(tokens, starts, durs):
    """把 token 序列还原成「可见字符单元」列表 [{start, end, text}]。

    Haas 的 tokens.txt 是「逐字」词表 + 256 个 <0xNN> 字节回退 token：
    罕见字 / emoji 会被拆成多个 <0xNN>，**直接拼 token 字符串会得到
    「<0xE3><0x81>」这种垃圾字幕**。这里把连续的字节 token 还原成真正的
    UTF-8 字符（时间跨度取这一组首尾），普通逐字 token 直接作为单元。
    还原后的 text 拼接应等于识别引擎给出的 res["text"]（调用方会核对）。
    """
    units = []
    i = 0
    n = len(tokens)
    while i < n:
        if _parse_byte_token(tokens[i]) is not None:
            buf = bytearray()
            s0 = starts[i]
            e0 = starts[i] + durs[i]
            j = i
            while j < n:
                bj = _parse_byte_token(tokens[j])
                if bj is None:
                    break
                buf.append(bj)
                e0 = starts[j] + durs[j]
                j += 1
            try:
                dec = bytes(buf).decode("utf-8")
            except UnicodeDecodeError:
                dec = bytes(buf).decode("utf-8", "ignore")
            units.append({"start": s0, "end": e0, "text": dec})
            i = j
        else:
            units.append({"start": starts[i],
                          "end": starts[i] + durs[i],
                          "text": str(tokens[i])})
            i += 1
    return units


def split_phrase_rows(res, seg_start, seg_end):
    """把一次识别结果按词级时间戳切成「短语级」多行（P0，仅 Haas 用）。

    输入 res 是 recognize() 的返回：{text, conf, tokens, timestamps,
    durations}，timestamps/durations 是**相对本次识别音频（即
    [seg_start, seg_end) 这一段）**的秒数。
    返回 [{"start": float, "end": float, "text": str}, ...]；start 单调递增，
    且全部夹在 [seg_start, seg_end] 内。无可用 token 时返回 []。

    切分规则：
      · 逐 token 成段：start=timestamps[i]，end=start+durations[i]
      · timestamps[0] 恒为 0 占位不可信：首 token 起点对齐 timestamps[1]
      · 纯标点 token 粘回前一项，不单独成行
      · 相邻 token 间隔 >=400ms / 累计时长 >=5s / 累计字数 >=20 字 → 候选切点
      · 候选切点若会劈开词（汉字/片假名后接送假名等），前移到最近安全边界
        （标点后 / 助词后 / 停顿后）；找不到才硬切（上限 24 字）
      · 合并时长 <1.0s 的碎片到相邻段；不留单字假名行、不劈送假名
    """
    toks = list(res.get("tokens") or [])
    ts = [float(x) for x in (res.get("timestamps") or [])]
    dur = [float(x) for x in (res.get("durations") or [])]
    n = min(len(toks), len(ts))
    if n <= 0:
        return []

    # ── 逐 token 时长：缺 durations 时用相邻时间戳差兜底（极端情况 0.2s）──
    durs = []
    for i in range(n):
        if i < len(dur) and dur[i] > 0:
            durs.append(dur[i])
        elif i + 1 < n and ts[i + 1] > ts[i]:
            durs.append(ts[i + 1] - ts[i])
        else:
            durs.append(0.2)

    # ── 逐 token 起点（相对本段）。timestamps[0]==0 是占位，不可信 ──
    starts = list(ts[:n])
    if n >= 2 and abs(ts[0]) < 1e-6:
        starts[0] = ts[1]
    # 占位会让 token0/token1 起跑线重合，抬到不低于前一项，避免乱序
    for i in range(1, n):
        if starts[i] < starts[i - 1]:
            starts[i] = starts[i - 1]

    # ── 相对→绝对时间；把 token 还原成可见字符单元（处理 <0xNN> 字节回退）──
    abs_starts = [seg_start + max(0.0, starts[i]) for i in range(n)]
    units = _tokens_to_units(toks[:n], abs_starts, durs)

    # 安全网：还原出的文本必须与识别引擎的 res.text 一致，否则说明 token
    #   结构超出预期（还有别的特殊 token）→ 退回「一段一行」：宁可少切，
    #   也绝不出「<0xE3><0x81>」这种垃圾字幕。
    res_text = str(res.get("text") or "").strip()
    _joined = "".join(u["text"] for u in units)

    def _norm(s):
        return s.replace(" ", "").replace("\u3000", "")

    if res_text and _norm(_joined) != _norm(res_text):
        return [{"start": seg_start, "end": seg_end, "text": res_text}]

    # ── 合并纯标点单元，不单独成行 ──
    items = []
    prefix = ""
    for u in units:
        txt = u["text"]
        if _is_punct_token(txt):
            if items:
                items[-1]["end"] = max(items[-1]["end"], u["end"])
                items[-1]["text"] += txt
            else:
                prefix += txt
            continue
        if prefix:
            txt = prefix + txt
            prefix = ""
        items.append({"start": u["start"], "end": u["end"], "text": txt})
    if not items:
        if prefix.strip():
            items.append({"start": seg_start, "end": seg_end, "text": prefix})
        else:
            return []

    # ── 词感知切点：不在字间盲目切，优先「标点后 / 助词后 / 停顿后」──
    #   Haas 是「逐字」token，切在任意字边界很容易把词劈开（被|疑者、
    #   ぶ|ち込んで）。这里把「词内切」判为不安全，尽量前移到最近安全
    #   边界；实在找不到才硬切（上限放宽到 24 字）。
    _PARTICLES = set("をがはにでとへものやかねよなわぞぜさ")

    def _is_kanji(ch):
        return "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"

    def _is_katakana(ch):
        return 0x30A0 <= ord(ch) <= 0x30FF

    def _is_hiragana(ch):
        return 0x3040 <= ord(ch) <= 0x309F

    def _is_punct_char(ch):
        if ch == "ー":
            return False
        cat = unicodedata.category(ch)
        return cat.startswith("P") or cat.startswith("Z")

    def _charcount(t):
        return sum(1 for c in t if not c.isspace())

    def _span_chars(a, b):
        return sum(_charcount(items[k]["text"]) for k in range(a, b + 1))

    def _safe_boundary(a, b):
        """items[a] | items[b] 之间切，是否「不劈开词」。"""
        pa = items[a]["text"]
        nb = items[b]["text"]
        if not pa or not nb:
            return True
        # 停顿 >=400ms：天然断句点，安全
        if items[b]["start"] - items[a]["end"] >= 0.4:
            return True
        last = pa[-1]
        if _is_punct_char(last):
            return True
        if last in _PARTICLES:
            # 「な」后接平假名多半是词内（となって / みな…），不切
            if last == "な" and _is_hiragana(nb[0]):
                return False
            return True
        return False

    SOFT = 20          # 软上限：正常一行最多 20 字（空格不计）
    HARD = 24          # 硬切上限：放宽到 24 字
    MAXSPAN = 5.0

    spans_idx = []     # [(i0, i1)] 闭区间
    i = 0
    N = len(items)
    while i < N:
        j = i
        while j + 1 < N:
            gap_n = items[j + 1]["start"] - items[j]["end"]
            span_n = items[j + 1]["end"] - items[i]["start"]
            if gap_n >= 0.4 or span_n > MAXSPAN or _span_chars(i, j + 1) > SOFT:
                break
            j += 1
        if j >= N - 1:
            spans_idx.append((i, N - 1))
            break
        # 因「停顿」而停：这个边界本身就是天然安全断点
        if items[j + 1]["start"] - items[j]["end"] >= 0.4:
            spans_idx.append((i, j))
            i = j + 1
            continue
        # 因字数/时长到顶而停：在 [i, j] 里找「最靠后的安全边界」回退
        k_cut = None
        for k in range(j, i - 1, -1):
            if k + 1 < N and _safe_boundary(k, k + 1):
                k_cut = k
                break
        if k_cut is not None and k_cut >= i:
            spans_idx.append((i, k_cut))
            i = k_cut + 1
            continue
        # 软区间内没有安全边界：放宽到 HARD 字再找一次（仍不超过 5s/停顿）
        j2 = j
        while j2 + 1 < N:
            if items[j2 + 1]["start"] - items[j2]["end"] >= 0.4:
                break
            if items[j2 + 1]["end"] - items[i]["start"] > MAXSPAN:
                break
            if _span_chars(i, j2 + 1) > HARD:
                break
            j2 += 1
        k2 = None
        for k in range(j2, j - 1, -1):
            if k + 1 < N and _safe_boundary(k, k + 1):
                k2 = k
                break
        if k2 is not None:
            spans_idx.append((i, k2))
            i = k2 + 1
            continue
        # 实在找不到安全边界：硬切在 j（<=SOFT 字）
        spans_idx.append((i, j))
        i = j + 1

    phrases = []
    for (a, b) in spans_idx:
        phrases.append({"start": items[a]["start"],
                        "end": items[b]["end"],
                        "text": "".join(items[k]["text"] for k in range(a, b + 1))})

    # ── 合并时长 <1.0s 的碎片到相邻段 ──
    merged = []
    carry = None
    for p in phrases:
        cand = p
        if carry is not None:
            cand = {"start": carry["start"],
                    "end": max(carry["end"], p["end"]),
                    "text": carry["text"] + p["text"]}
        if (cand["end"] - cand["start"]) < 1.0:
            carry = cand
        else:
            merged.append(cand)
            carry = None
    if carry is not None:
        if merged:
            merged[-1]["end"] = max(merged[-1]["end"], carry["end"])
            merged[-1]["text"] += carry["text"]
        else:
            merged.append(carry)

    # ── 安全网：绝不留「单字假名单独成行」，也绝不把「汉字/片假名 |
    #   平假名(送假名)」劈成两行（本次主目标）。违规短行并进相邻行。──
    def _lone_kana(t):
        s = t.strip()
        return len(s) == 1 and (_is_hiragana(s) or _is_katakana(s))

    changed = True
    while changed and len(merged) > 1:
        changed = False
        for idx in range(len(merged) - 1):
            left = merged[idx]
            right = merged[idx + 1]
            lc = left["text"].rstrip()
            rc = right["text"].lstrip()
            if _lone_kana(left["text"]):
                # 行首孤立假名 → 并入下一行
                right["text"] = left["text"] + right["text"]
                right["start"] = min(left["start"], right["start"])
                del merged[idx]
                changed = True
                break
            if _lone_kana(right["text"]):
                # 行尾孤立假名 → 优先并入下一行（后句），没有下一行才并入前一行
                if idx + 2 < len(merged):
                    nxt = merged[idx + 2]
                    nxt["text"] = right["text"] + nxt["text"]
                    nxt["start"] = min(right["start"], nxt["start"])
                    del merged[idx + 1]
                else:
                    left["text"] = left["text"] + right["text"]
                    left["end"] = max(left["end"], right["end"])
                    del merged[idx + 1]
                changed = True
                break
            # 汉字/片假名结尾 + 平假名开头 = 送假名被劈开 → 并回一行
            if lc and rc and (_is_kanji(lc[-1]) or _is_katakana(lc[-1])) and _is_hiragana(rc[0]):
                left["text"] = left["text"] + right["text"]
                left["end"] = max(left["end"], right["end"])
                del merged[idx + 1]
                changed = True
                break

    # ── 夹到 [seg_start, seg_end] 且 start 单调递增 ──
    out = []
    last_start = seg_start
    for p in merged:
        st = min(max(p["start"], seg_start), seg_end)
        st = max(st, last_start)
        en = min(max(p["end"], st), seg_end)
        txt = p["text"].strip()
        if not txt:
            continue
        last_start = st
        out.append({"start": round(st, 3), "end": round(en, 3), "text": txt})
    return out


def merge_segments(segs, gap_sec=0.6, max_sec=10.0):
    """合并短停顿，但绝不把连续对话粘成一整屏字幕。

    Silero 已用 ``max_speech_duration_s=10`` 限制单个原始段；旧代码随后又把
    间隔小于 0.6 秒的段无限合并，连续对话可能从 1:20 一路粘到 2:23，最终
    63 秒、十几句话同时显示。合并后的跨度达到 ``max_sec`` 就另起一段。
    """
    merged = []
    for s in segs:
        can_join = False
        if merged:
            gap = (s["start"] - merged[-1]["end"]) / 16000.0
            joined_span = (s["end"] - merged[-1]["start"]) / 16000.0
            can_join = gap < gap_sec and joined_span <= max_sec
        if can_join:
            merged[-1]["end"] = s["end"]
        else:
            merged.append({"start": s["start"], "end": s["end"]})
    return merged


def split_long_segments(segs, max_sec=12.0):
    """把过长的语音段强制切开（v1.30.3）。

    ★ 为什么必须切：实测 ASMR 素材上 ASMR-VAD 会判出「连续语音」的
      超长段 —— 最长 64.2 秒（真实对话里有换气和停顿，但没到 VAD 的
      静音阈值），561 条里有 23 条 >12 秒。

    后果有两层：
      1. 识别引擎按段送，超长段一次性出几十个字，字幕一屏放不下
      2. 一句字幕持续 64 秒，播放器上等于「一直不换行」

    切法：段内若已有更细的静音边界（不做二次 VAD，省算力），
    没有就按 ceil(时长/max_sec) 均分 —— 均分点落在词中间的概率不高，
    而且比「一句 64 秒」好得多。
    """
    out = []
    for a, b in segs:
        dur = b - a
        if dur <= max_sec:
            out.append((a, b))
            continue
        n = int(dur // max_sec) + 1
        step = dur / n
        for k in range(n):
            out.append((a + k * step, min(a + (k + 1) * step, b)))
    return out


def pad_segments(segs, pad, dur):
    """把每段前后各外扩 pad 秒，但不许越过相邻段的中点。

    Silero 的 speech_pad_ms 只加在原始段上，合并后句首句尾仍可能被切掉
    半个音节（实测「こっちから」被切成「こっち」）。这里统一再松一点。
    """
    out = []
    for i, (a, b) in enumerate(segs):
        lo = segs[i - 1][1] if i > 0 else 0.0
        hi = segs[i + 1][0] if i + 1 < len(segs) else dur
        na = max(lo, a - pad)
        nb = min(hi, b + pad)
        out.append((na, nb))
    return out


def scan_holes(segs, dur, min_hole):
    """返回 VAD 完全没覆盖、且长度 >= min_hole 的空白区间。"""
    holes = []
    prev = 0.0
    for a, b in segs:
        if a - prev >= min_hole:
            holes.append((prev, a))
        prev = max(prev, b)
    if dur - prev >= min_hole:
        holes.append((prev, dur))
    return holes


def _write_tmp(wav16, a, b):
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(tmp, wav16[int(a * 16000):int(b * 16000)], 16000)
    return tmp


def recognize(wav16, a, b):
    """识别 [a,b) 区间，返回 dict(text, conf, tokens, timestamps)。"""
    tmp = _write_tmp(wav16, a, b)
    try:
        if _HAS_EX:
            return asr.transcribe_ex(tmp)
        return {"text": asr.transcribe(tmp), "conf": 1.0,
                "tokens": [], "timestamps": [], "durations": []}
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def keep_scan(res):
    """补扫结果是否可信。空文本直接丢；置信度低则视为幻觉。"""
    text = (res.get("text") or "").strip()
    if not text:
        return False
    core = text.strip("。、，,.!?！？…ー~～ 　")
    if not core:
        return False                      # 只剩标点
    conf = float(res.get("conf") or 0.0)
    if conf < MIN_CONF:
        return False
    if len(core) <= 3 and conf < MIN_CONF_SHORT:
        return False                      # 「れろれろ」「くん。」这类碎片
    return True


def refine_span(res, win_start, win_len):
    """用词级时间戳把补扫窗口收窄到真实语音范围。

    ★ Haas-ja 的 ``timestamps[0]`` 恒为 0（占位），不可信；从第二个开始才是
      真实起点。实测 t=135s 的窗口「これ」标 0.00s、「いい」标 8.32s，
      说明语音其实在窗口尾部——不修的话字幕会从窗口开头挂 6 秒。
    相邻间隔的中位数用来估一个 token 的时长，这样中间夹着长静音也不会
    把语音范围拉满整个窗口。
    """
    ts = [float(x) for x in (res.get("timestamps") or [])]
    if len(ts) < 2:
        return round(win_start, 2), round(win_start + win_len, 2)

    body = ts[1:]
    gaps = sorted(ts[i + 1] - ts[i] for i in range(len(ts) - 1)
                  if ts[i + 1] >= ts[i])
    avg = gaps[len(gaps) // 2] if gaps else 0.25
    avg = min(max(avg, 0.08), 0.60)       # 夹住，防极端值

    start = win_start + max(0.0, body[0] - avg)
    end = win_start + min(win_len, ts[-1] + avg * 2.0)
    if end - start < 0.6:                 # 收窄过头，退回窗口中段
        mid = win_start + win_len / 2.0
        start, end = mid - 0.3, mid + 0.3
    return round(start, 2), round(end, 2)


# ── P1-A 体检纯函数（与主流程解耦，便于单独构造病态输入自测）──
def _audit_charcount(t):
    """非空白字符数（字幕「字数」口径）。"""
    return sum(1 for c in t if not c.isspace())


def _audit_repeat_unit(text, max_unit=40, min_rep=4, min_cov=0.5):
    """A2 复读检测：文本由 1–40 字单元重复 >=4 次且覆盖 >=50% → 退化。

    返回 (命中, 单元长度, 重复次数)。以文本开头为锚，允许尾部残差，
    覆盖按「重复部分字数 / 总字数」计算。
    """
    t = "".join(ch for ch in text if not ch.isspace())
    L = len(t)
    if L < min_rep:
        return False, 0, 0
    best = (False, 0, 0)
    for u in range(1, min(max_unit, L // min_rep) + 1):
        unit = t[:u]
        rep = 0
        while (rep + 1) * u <= L and t[rep * u:(rep + 1) * u] == unit:
            rep += 1
        cov = (rep * u) / float(L)
        if rep >= min_rep and cov >= min_cov:
            if (not best[0]) or rep * u > best[1] * best[2]:
                best = (True, u, rep)
    return best


def _audit_sparse(text, dur, min_cps=2.0):
    """A3 稀疏判据：字数 / 时长 < 2 字/秒 → (命中, 实际字每秒)。"""
    n = _audit_charcount(text)
    if dur <= 0:
        return False, 0.0
    cps = n / float(dur)
    return (cps < min_cps), cps


def _audit_script(text, min_kanji=4, noncjk_min=4, noncjk_ratio=0.5):
    """A4 文字系统校验。

    · 不含任何假名、却含 >=4 个汉字 → 判脚本异常（日语应有假名）
    · 非中日文字母（拉丁/西里尔/希腊/韩文…）占比 >=50% 且 >=4 个 → 异常
    返回 (命中, 原因标签)。
    """
    kana = kanji = other_alpha = 0
    for ch in text:
        if ch.isspace():
            continue
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:                      # 平假名 + 片假名
            kana += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            kanji += 1
        elif ch.isalpha():                              # 非中日文字母
            other_alpha += 1
    if kana == 0 and kanji >= min_kanji:
        return True, "no_kana_kanji"
    letters = kana + kanji + other_alpha
    if letters and other_alpha >= noncjk_min and \
            other_alpha / float(letters) >= noncjk_ratio:
        return True, "non_cjk"
    return False, ""


def _audit_window(idx, a, b, text):
    """对单个 VAD 窗口的识别结果做 A1–A4 体检，返回命中的原因列表。

    只统计与打印；是否落盘由调用方按 AUDIT 开关决定。
    """
    reasons = []
    if not text:
        AUDIT_STATS["empty"] += 1
        print(f"  [空返回] {idx}/{total} 窗口 {a:.2f}-{b:.2f}s", flush=True)
        reasons.append("empty")
        return reasons
    _hit, _u, _rep = _audit_repeat_unit(text)
    if _hit:
        AUDIT_STATS["repeat"] += 1
        print(f"  [复读] {idx}/{total} 窗口 {a:.2f}-{b:.2f}s"
              f" 单元{_u}字×{_rep}", flush=True)
        reasons.append("repeat")
    _sp, _cps = _audit_sparse(text, b - a)
    if _sp:
        AUDIT_STATS["sparse"] += 1
        print(f"  [稀疏] {idx}/{total} 窗口 {a:.2f}-{b:.2f}s"
              f" {_cps:.2f}字/秒", flush=True)
        reasons.append("sparse")
    _sc, _why = _audit_script(text)
    if _sc:
        AUDIT_STATS["script"] += 1
        print(f"  [文字系统] {idx}/{total} 窗口 {a:.2f}-{b:.2f}s"
              f"（{_why}）", flush=True)
        reasons.append("script")
    return reasons


for idx, fp in enumerate(files, 1):
    stem = os.path.splitext(os.path.basename(fp))[0]
    out = os.path.join(VAD_DIR, stem + ".json")
    print(f"\n处理: {os.path.basename(fp)}", flush=True)
    try:
        wav16 = read_audio(fp, sampling_rate=16000)
        dur = len(wav16) / 16000.0

        if asmr_vad is not None:
            # ★ v1.30.3：ASMR 专用 VAD（约 500h 日文 ASMR 训练，标签含
            #   whispered-speech）。PC 实测（3 素材各 10 分钟，同 ASR，
            #   唯一变量是 VAD）：
            #     CER  31.4% → 25.8%（-5.6 点）
            #     命中率 65.8% → 70.1%（+4.3 点）
            #   三个素材方向一致，速度基本持平（185s vs 190s）。
            #   段数更少更整（78~84 vs 127~128），碎片更少。
            #   模型缺失/加载失败时 asmr_vad 为 None，自动走下面 Silero 分支。
            _sec = asmr_vad.segments(
                wav16, threshold=0.5, min_speech=0.3,
                min_silence=0.4, pad=0.0, normalize=True)
            seg_sec = [(a, b) for a, b in _sec]
            _vad_name = "ASMR-VAD"
        else:
            segs = get_speech_timestamps(
                wav16, vad, sampling_rate=16000,
                min_speech_duration_ms=300,
                # ★ v1.30.2 VAD 放宽（79 条音频 × 5 组参数网格实测）：
                #   阈值 0.5→0.35、静音切分 600→400ms，能把官方字幕里
                #   「听得到但没圈进语音段」的漏检从 28.2% 提到 31.5%，
                #   识别时长只 +4%。再放宽（0.3/300ms）只多救 3 个点，
                #   却开始圈喘息/水声 —— 幻觉由置信度闸（MIN_CONF）兜底，
                #   不值得再冒。
                min_silence_duration_ms=400,
                speech_pad_ms=120,
                threshold=0.35,
                max_speech_duration_s=10,
            )
            segs = merge_segments(segs)
            seg_sec = [(s["start"] / 16000.0, s["end"] / 16000.0) for s in segs]
            _vad_name = "Silero"

        # ★ v1.30.3：先切超长段（>12s），再外扩。
        #   顺序很重要：先外扩会把本来 11 秒的段推到 12+ 秒，
        #   而且外扩后相邻段边界更近，再切容易切错。
        _n_long = sum(1 for a, b in seg_sec if b - a > 12.0)
        seg_sec = split_long_segments(seg_sec, MAX_SEG_SEC)
        if _n_long:
            print(f"  [切分] {_n_long} 条超长段已切开（上限 {MAX_SEG_SEC:.0f}s）")
        seg_sec = pad_segments(seg_sec, VAD_PAD_SEC, dur)

        covered = sum(b - a for a, b in seg_sec)
        print(f"  VAD[{_vad_name}] {len(seg_sec)} 段，覆盖 {covered:.1f}s "
              f"({covered / max(0.1, dur) * 100:.1f}%)", flush=True)

        rows = []
        _lc = []          # 本文件 lowconf 记录（窗口起止 + 原因）
        # ★ v1.30.3：段进度（借鉴安卓版设计）。
        #   为什么需要：ASR 阶段一跑十几分钟，界面只知道"在第2步"，
        #   用户看到进度条不动会以为卡死。这里按段打点，输出
        #   已处理段数/总段数 + 每分钟处理几段 + 预计剩余，
        #   同时用 @@EV@@ 让界面能读（协议见 events.py）。
        _n_total = len([1 for a, b in seg_sec if b - a >= 0.15])
        _t_seg0 = time.time()
        _t_last_emit = 0.0
        _done = 0
        for a, b in seg_sec:
            if b - a < 0.15:
                continue
            res = recognize(wav16, a, b)
            _text = (res.get("text") or "")
            # ★ P1-A 体检（A1–A4）：空返回/复读/稀疏/文字系统
            _reasons = _audit_window(idx, a, b, _text)
            if not _text:
                fail += 1          # A1：空返回计入 fail，不再静默
            # A2：复读可重试一次（仅开关开启时）；重试仍退化则保留原文并标注
            if "repeat" in _reasons and AUDIT:
                _res2 = recognize(wav16, a, b)
                _t2 = (_res2.get("text") or "")
                if _t2 and not _audit_repeat_unit(_t2)[0]:
                    res = _res2
                    _text = _t2
                    _reasons[_reasons.index("repeat")] = "repeat(retry_fixed)"
                else:
                    _reasons[_reasons.index("repeat")] = "repeat(retry_still)"
                    print(f"  [复读-仍退化] 窗口 {a:.2f}-{b:.2f}s 保留原文",
                          flush=True)
            for _r in _reasons:
                _lc.append(f"{a:.2f}-{b:.2f}\t{_r}")
            if _text:
                # ★ P0：开关打开且引擎返回 durations（Haas/TDT）→ 按词级
                #   时间戳展开成短语多行；否则（SenseVoice 回退 / 无
                #   durations）保持旧的「一段一行」，行为完全不变。
                if PHRASE_SPLIT and res.get("durations"):
                    rows.extend(split_phrase_rows(res, a, b))
                else:
                    rows.append({
                        "start": round(a, 2),
                        "end": round(b, 2),
                        "text": _text,
                    })
            # ★ 段进度：每 5 段或每 3 秒打点（每段都打会把日志刷爆）。
            #
            #   v1.30.9 把间隔从 20 段改成 5 段：ASMR 素材常见 20~30 段，
            #   20 段的间隔意味着前半程界面完全没有反馈（用户实测截图里
            #   「第2步 语音转写 0 分 17 秒」整行是空的）。
            _done += 1
            _now2 = time.time()
            if (_done % 5 == 0 or _done == _n_total
                    or _now2 - _t_last_emit > 3.0):
                _t_last_emit = _now2
                _el = _now2 - _t_seg0
                _spm = _done / max(0.01, _el) * 60.0      # 每分钟处理几段
                _left = (_n_total - _done) / max(0.001, _spm) if _spm > 0 else 0
                print(f"    识别 {_done}/{_n_total} 段"
                      f"（{_done / max(1, _n_total) * 100:.0f}%）"
                      f"  {_spm:.1f} 段/分  剩约 {_left:.0f} 分", flush=True)
                emit("segs", _done, _n_total, round(_spm, 2), int(_left))
                # ★ C1：结构化进度行（额外输出，不动既有日志）。
                #   pct = (已完成文件 + 当前文件窗口进度) / 总文件数，跨文件单调不减。
                if PROGRESS_JSON:
                    _pj_pct = int(round(
                        ((idx - 1) + _done / max(1, _n_total))
                        / max(1, total) * 100))
                    _pj_pct = max(0, min(100, _pj_pct))
                    try:
                        print("@@PJ@@ " + json.dumps(
                            {"stage": "asr", "cur": _done, "total": _n_total,
                             "pct": _pj_pct,
                             "msg": os.path.basename(fp)},
                            ensure_ascii=False), flush=True)
                    except Exception:
                        pass
                if _ST2 is not None:
                    try:
                        _s2 = _ST2.poll()
                        if _s2:
                            emit("stat", _s2)
                    except Exception:
                        pass

        # ── 漏段补扫 ──
        holes = scan_holes(seg_sec, dur, MIN_HOLE_SEC)
        n_scan = 0
        scan_rows = []
        for ha, hb in holes:
            cur = ha + SCAN_EDGE
            stop = hb - SCAN_EDGE
            while cur < stop:
                nxt = min(cur + SCAN_WIN, stop)
                if nxt - cur >= SCAN_MIN_SEC:
                    n_scan += 1
                    res = recognize(wav16, cur, nxt)
                    if keep_scan(res):
                        s2, e2 = refine_span(res, cur, nxt - cur)
                        scan_rows.append((s2, e2, res["text"]))
                    # 大文件补扫很慢（实测约为纯 VAD 的 8 倍），
                    # 中途报进度，否则界面看起来像卡死。
                    if n_scan % 10 == 0:
                        print(f"    补扫 {n_scan} 窗"
                              f"（{cur / max(0.1, dur) * 100:.0f}%）",
                              flush=True)

                cur = nxt

        # ── 跨窗口重复幻觉过滤 ──
        #
        # 实测 Haas-ja 对某些环境音会**固定输出同一句话**（真实素材里
        # 「音楽」在 63/134/253/263 秒四处不连续位置反复出现，置信度
        # 都过 0.5）。真台词极少在短时间内一字不差重复这么多次，
        # 所以对**短文本**做计数过滤；长句不动，避免误杀正常复述。
        def _norm(t):
            return t.strip("。、，,.!?！？…ー~～ 　")

        from collections import Counter
        cnt = Counter(_norm(t) for _, _, t in scan_rows)
        n_rep = 0
        for s2, e2, txt in scan_rows:
            key = _norm(txt)
            if len(key) <= 8 and cnt[key] >= REPEAT_MIN:
                n_rep += 1
                continue
            rows.append({"start": s2, "end": e2, "text": txt})

        rows.sort(key=lambda r: r["start"])
        # ★ 2026-12-10：碎片行合并后处理（ASMR_SHORT_MERGE 开关，默认开；设 0 关闭）。
        if os.environ.get("ASMR_SHORT_MERGE", "1").strip() != "0" and rows:
            try:
                from short_merge import merge_short_rows
                _m_in = []
                for _row in rows:
                    _d = dict(_row)
                    _d["zh"] = _d.get("text", "")
                    _m_in.append(_d)
                _m_out, _m_st = merge_short_rows(_m_in)
                _rows2 = []
                for _row in _m_out:
                    _d = dict(_row)
                    _t2 = _d.pop("zh", "")
                    _d["text"] = _t2
                    _rows2.append(_d)
                rows = _rows2
                print(f"  [碎片合并] 合并 {_m_st['merged']} 行，"
                      f"≤1字 {_m_st['short_before']}→{_m_st['short_after']}",
                      flush=True)
            except Exception as _e:
                print(f"  [碎片合并] 跳过（{type(_e).__name__}: {_e}）", flush=True)

        with open(out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        extra = ""
        if n_scan:
            extra = f"，补扫 {n_scan} 窗留 {len(scan_rows)}"
            if n_rep:
                extra += f"（去重复幻觉 {n_rep}）"
        print(f"  转写完成：{len(rows)} 段{extra}", flush=True)
        # ★ A1/A2/A3/A4：本文件的 lowconf 记录落盘（仅开关开启且有命中）
        if AUDIT and _lc:
            try:
                os.makedirs(AUDIT_DIR, exist_ok=True)
                _lcf = os.path.join(AUDIT_DIR, stem + ".lowconf.txt")
                with open(_lcf, "w", encoding="utf-8") as _lf:
                    _lf.write("\n".join(_lc) + "\n")
                print(f"  体检：lowconf {len(_lc)} 条 → {_lcf}", flush=True)
            except OSError as _e:
                print(f"  [体检] lowconf 写入失败：{_e}", flush=True)
        ok += 1
    except Exception as e:
        print(f"  [跳过] {type(e).__name__}: {e}", flush=True)
        import traceback
        traceback.print_exc()
        fail += 1
        continue

    pct = idx * 100.0 / total
    bar = "#" * int(pct / 5)
    el = int(time.time() - t_start)
    print(f"  {pct:3.0f}%|{bar:<20}| {idx}/{total} "
          f"[{el // 60:02d}:{el % 60:02d}<00:00]", flush=True)

print(f"体检：空返回 {AUDIT_STATS['empty']} / 复读 {AUDIT_STATS['repeat']} / "
      f"稀疏 {AUDIT_STATS['sparse']} / 文字系统 {AUDIT_STATS['script']}")
print(f"\n兼容模式转写完成：成功 {ok} 个，失败 {fail} 个")
if ok == 0:
    print("[失败] 没有任何音频转写成功")
    sys.exit(1)
