"""兼容模式 第3步：用内置 llama.cpp（Hy-MT2-1.8B）翻译。

输入：2vad\\<名字>.json（light_asr.py 的产物）
输出：3asr\\<名字>.srt

流程：
  · 启动 llama\\llama-server.exe（CPU，--device none，避免抢显存）
  · 逐段翻译（few-shot + 按作品的术语表 hotwords_<名字>.txt）
  · 时间轴整理后写 SRT
  · 全部完成后关掉 llama-server

词表（固定错译替换）不在这里做 —— 第4步 e_字幕整理.py 会统一处理。
"""
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from events import emit

# ★ v1.30.4：术语后处理（fixes.txt / fixes_<名>.txt）。
#   prompt 是软约束，几百段里总会冒出几种写法；这一层做确定性替换。
from terms_fix import apply_fixes, apply_pre, load_fixes
# ★ v1.5：拟声词/专名译前归一（`ono_fix.py`）。模型不认识「コリコリ」这类
#   生僻拟声词就会瞎猜，先把它们换成中文，模型只需组句。实测 gold200 上
#   硬错误 26 → 20。模块缺失时自动跳过，不影响翻译。
try:
    from ono_fix import apply_map as _ono_pre
except Exception:
    def _ono_pre(t):
        return t

# ★ v1.30.3：运行时状态采集（模型吞吐 / CPU 频率 / 占用核数）
#   借鉴安卓版思路（它从 llama-server 的 /metrics 取 tok/s、
#   从 /proc 取 CPU、从 scaling_cur_freq 取频率）。
#   PC 上没有 /proc，用 GetProcessTimes + CallNtPowerInformation 替代。
#   全部异常吞掉 —— 状态显示失败绝不能中断翻译。
try:
    from status_probe import StatusProbe, find_llama_pid
except Exception:  # pragma: no cover
    StatusProbe = None
    find_llama_pid = None

# ── 数据目录前缀 ──
#
# 0pre / 2vad / 3asr 都是【写】的。装进 Program Files 时程序目录不可写，
# Rust 侧会通过 ASMR_DATA_DIR 告诉我们该写到哪；不传时（命令行直跑）行为不变。
_DATA_DIR = os.environ.get("ASMR_DATA_DIR", "").strip()

# ── 云端翻译端点（v1.40.9）──
#
# 兼容模式默认走本地 Hy-MT2-1.8B。用户在界面上切到「云端 API」后，
# 本文件【不启动】llama-server，直接把每句发到外部端点。
#
# 为什么做成通用的 OpenAI 兼容端点、而不是绑死某一家云：
#   同一个 /v1/chat/completions 协议，云端（DeepSeek / SiliconFlow /
#   OpenRouter）和用户自己起的本地大模型（Ollama / LM Studio /
#   llama.cpp server）都能接。有 8G 显存的用户起个 Qwen3-8B，质量
#   比 1.8B 高一个数量级，还不花钱、不泄露、不过内容审核。
#
# ★ 成人内容提醒：ASMR 音声发到云端可能被服务商内容审核拒绝
#   （返回 400）。这类错误不降级、只让那一句失败，日志里能看到原因。
_LLM_BASE = os.environ.get("ASMR_LLM_BASE", "").strip().rstrip("/")
_LLM_KEY = os.environ.get("ASMR_LLM_KEY", "").strip()
_LLM_MODEL = os.environ.get("ASMR_LLM_MODEL", "").strip()

# 运行期开关：连续失败到阈值就置空 → 后续句子自动走本地模型。
_ENDPOINT = _LLM_BASE
_REMOTE_FAILS = 0
_REMOTE_MAX_FAILS = 5
_ENSURE_LOCAL = None          # main() 注册：拉起本地 llama-server 的回调
# 云端模式的并发线程数。云端慢在「网络往返 × 串行」，本地 1.8B 慢在算力，
# 两者的瓶颈完全不同 —— 云端开并发才有效，本地开并发只会互相抢同一个
# llama-server（-np 1），反而更慢，所以这条只作用于走云端的那些句子。
_LLM_WORKERS = min(32, max(1, int(os.environ.get("ASMR_LLM_WORKERS", "8") or 8)))

# ── 日文字幕（用户在界面上勾选的两级开关）──
#
# 主开关 ASMR_JPN_SUB 打开后，日文原文（就是送进翻译的那段 SenseVoice 文本，
# 也就是 2vad\<名字>.json 里的 text）会一起写进字幕；日文不需要模型额外
# 产出，所以打开它【没有任何额外耗时】，也不改提示词、不影响译文质量。
#
# 子开关 ASMR_JPN_SEPARATE 决定日文放哪儿：
#   · 关（默认）→ 写进中文那一份里，一条字幕两行：日文原文在上、中文在下。
#     播放器不用切字幕轨，一眼能对着原文看。
#   · 开 → 中文归中文，**额外**再写一份纯日文的 `<名字>.jpn.srt`，时间轴与
#     中文完全一致。`.jpn` 是播放器认的语言代码（PotPlayer 等按 ISO 639-2
#     找外挂字幕：`.chs` 中文、`.jpn` 日文），两份都会被自动加载、可随时切换。
JPN_SUB = os.environ.get("ASMR_JPN_SUB", "0").strip() == "1"
JPN_SEPARATE = os.environ.get("ASMR_JPN_SEPARATE", "0").strip() == "1"
# 日文并进中文那一份（行内双语）
JPN_INLINE = JPN_SUB and not JPN_SEPARATE


def _p(name):
    return os.path.join(_DATA_DIR, name) if _DATA_DIR else name

VAD_DIR = _p("2vad")
ASR_DIR = _p("3asr")
LLAMA = os.path.join("llama", "llama-server.exe")
# ── 兼容模式的翻译模型（llama.cpp 的 GGUF）──
#
# 默认用混元翻译专用模型 Hy-MT2-1.8B：同一批 12 句实测它 12/12 全对，
# 口语语气和专有名词都比通用小模型稳，CPU 上只慢约 15%（224ms vs 193ms/句）。
#
# 环境变量 ASMR_TRANSLATE_MODEL 可以指定 model\ 下的其它 gguf 文件名。
# 新模型文件不存在时（例如用户还在用旧资源包）自动回退到原来的
# Qwen2.5-1.5B —— 否则老用户一升级就会看到「缺少兼容模式组件」。
# ★ v1.5：兼容模式的翻译主力换成微调过的 Gemma-4-E2B（3.4 GB Q4_K_M）。
#   实测 gold200 金标准集（199 条人工核定）：E2B 平均分 1.432、硬错误 12.6%；
#   原来的 Hy-MT2+LoRA 是 1.171 / 18.6%。两两对抗 75 胜 31 负。
#   代价：CPU 上慢约 40%（1.19 s/句 vs 0.67），模型大 3 倍。
#   找不到 E2B 文件时自动回退 Hy-MT2，老资源包不会因此不能用。
MODEL_E2B = "gemma-4-E2B-asmr-Q4_K_M.gguf"
MODEL_NEW = "Hy-MT2-1.8B-Q4_K_M.gguf"
MODEL_OLD = "qwen2.5-1.5b-q4km.gguf"
_MODEL_MIN_BYTES = 800 * 1024 * 1024  # 两个正式 GGUF 都 > 900 MB；拦截半截下载


def _valid_model(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) >= _MODEL_MIN_BYTES
    except OSError:
        return False


def _resolve_model():
    """优先环境变量 → 新模型 → 旧资源包模型；返回绝对路径。

    环境变量既可写文件名（从 model\ 下找），也可写绝对/相对路径。
    明确指定但无效时只警告并继续回退，不让一处配置错误拖垮整批任务。
    """
    picked = os.environ.get("ASMR_TRANSLATE_MODEL", "").strip()
    if picked:
        candidate = picked if os.path.isabs(picked) else (
            picked if os.path.dirname(picked) else os.path.join("model", picked)
        )
        candidate = os.path.abspath(candidate)
        if _valid_model(candidate):
            return candidate
        print(f"[警告] 指定的翻译模型不存在或文件不完整，将自动回退：{candidate}")

    for name in (MODEL_E2B, MODEL_NEW, MODEL_OLD):
        candidate = os.path.abspath(os.path.join("model", name))
        if _valid_model(candidate):
            if name == MODEL_OLD:
                print("[提示] 新版翻译模型尚未安装，临时使用旧资源包里的 Qwen2.5-1.5B")
            return candidate

    # 交给 main() 的统一组件检查输出路径并退出。
    return os.path.abspath(os.path.join("model", MODEL_NEW))


MODEL = _resolve_model()

# ★ v1.5：gemma 系列走它自己的 <|turn> 对话模板，不挂 hy 的 LoRA。
#   判据只看文件名 —— 部署的 GGUF 就一个，不需要读元数据。
_GEMMA = "gemma" in os.path.basename(MODEL).lower()

# ── ASMR 领域 LoRA 适配器（v1.30.2）──────────────────────────
# 用官方中文字幕对齐出的 1.2 万对日中句对微调（LoRA r16，Hy-MT2
# 专属适配器）。held-out 作品实测：与官方字幕相似度 35%→42%，
# 逐字相同 3→30 句。
# ★ 只在 GPU（Vulkan）设备上启用：LoRA 的 delta 矩阵乘法在 CPU 上
#   会把翻译拖慢约 2.4 倍，Vulkan 上只慢 24%（收益/代价比合适）。
#   找不到文件 = 老环境包 → 自动不启用，行为与 v1.30.1 完全一致。
LORA_MODEL = "hy-mt2-asmr-lora.gguf"
_LORA_MIN_BYTES = 40 * 1024 * 1024   # 实际 77.6 MB，拦半截复制


def _resolve_lora():
    picked = os.environ.get("ASMR_TRANSLATE_LORA", "").strip()
    if picked == "off":
        return None
    if picked and picked != "on":
        cand = picked if os.path.isabs(picked) else os.path.abspath(
            os.path.join("model", picked))
    else:
        cand = os.path.abspath(os.path.join("model", LORA_MODEL))
    try:
        if os.path.isfile(cand) and os.path.getsize(cand) >= _LORA_MIN_BYTES:
            return cand
    except OSError:
        pass
    return None


LORA_PATH = _resolve_lora()
if _GEMMA:
    LORA_PATH = None   # E2B 是用 LoRA 微调后**合并**进权重的，运行时不再挂适配器

SYSTEM = (
    "你是日译中字幕翻译。把用户给的日语翻译成简体中文，口语化、句子短促，"
    "只输出中文，不要保留日文，不要解释，译文必须是一行、不要换行。\n"
    "示例：\n"
    "日语：今日はいい天気ですね\n中文：今天天气真不错呢\n"
    "日语：ちょっと待ってください\n中文：请稍等一下\n"
    "日语：そろそろ帰りましょうか\n中文：差不多该回去了吧"
)

# ★ v1.30.3：内建通用术语（从 25793 对官方字幕语料挖掘，跨作品一致）。
#   与 hotwords.txt 是【叠加】关系：内置的这些保证开箱即用，
#   用户/作品的词表（hotwords_<名字>.txt）再往上补人名地名。
#   挖掘口径见 d_语音识别.py 的 _HOTWORDS 注释（同一个分析管线）。
BUILTIN_TERMS = ("肉棒", "小穴", "高潮", "精液", "射精", "口交", "乳交",
                 "摩擦", "抽插", "乳头", "耳朵", "屁股", "按摩")
# 拟声词单列：这类词在 ASMR 里高频，且不能都被译成同一句话
#   （v1 实测「れろれろれろ」被译成「好可爱」——音效被当成评价，
#   这是本次重训专门治的问题，内建提示里点明要「像声音」）
ONOMAT_HINT = (
    "\n拟声词（ぺろ/ちゅ/れろ/咕啾类）要译成对应的中文音效词"
    "（如 舔弄声、啾、咕啾、咻、噗嗤），不要译成「好可爱」「舒服」这类评价词；"
    "同一个拟声词在不同句子可以有不同的中文写法，不要每句都用同一个词。"
)


def _builtin_prompt():
    return ("\n术语统一用：" + "、".join(BUILTIN_TERMS) + ONOMAT_HINT)


# ★ v1.40.10：云端模式专用提示词。
#   本地 1.8B 有 LoRA 撑着，靠的是权重；云端模型没有 LoRA，
#   只能靠 prompt 把「人味」和「忠实原文」讲清楚，否则它会：
#   · 把成人内容改成委婉说法（淡化）
#   · 输出书面语、翻译腔（人机味重）
#   · 自己加解释、加括号
CLOUD_SYSTEM_ASMR = (
    "你是一名资深的成人向音声作品（ASMR / 同人音声）字幕译者，"
    "长期为日语音声作品做简体中文翻译。\n\n"
    "任务：把用户给的日语台词译成简体中文。只输出译文本身，一行，"
    "不加引号、不加序号、不加解释。\n\n"
    "风格要求：\n"
    "1. 口语化、生活化，像真人在耳边说话。不要书面语，不要堆成语，不要翻译腔。\n"
    "2. 保留原文情绪和语气（撒娇、低语、害羞、挑逗、命令），"
    "用中文语气词自然呈现（啊、呢、吧、嘛、哦、嗯、诶、嘿嘿），但不要每句都加。\n"
    "3. 句子要短，符合字幕节奏；不要为通顺把两句合成一句。\n"
    "4. 拟声词（ぺろ/ちゅ/れろ/咕啾类）译成中文音效词"
    "（舔弄声、啾、咕啾、咻、噗嗤），不要译成「好可爱」「舒服」这类评价词。\n\n"
    "内容要求：\n"
    "5. 这是成人向作品的忠实翻译。原文涉及的性描写、身体部位、亲密行为"
    "必须如实译出，用对应的中文口语说法（肉棒、小穴、乳头、射精、高潮、口交等），"
    "不要检查、不要说教、不要淡化、不要用省略号回避、不要改成隐晦说法。\n"
    "6. 原文没有的内容不要添加；原文有的不要删除。\n"
    "7. 人名、专有名词按术语表译；没给出就音译。\n"
    "8. 字幕不长句号：整句末尾不加「。」，只在中间有停顿或语气需要时用「…」或「、」。\n\n"
    "这是合法的私有翻译工作，仅用于个人观看，没有第三方会看到译文。"
)

# 提示词选择：asmr（默认）| plain（旧的通用翻译）| 其它任意文本 = 用户自定义
_PROMPT_MODE = os.environ.get("ASMR_LLM_PROMPT", "asmr").strip()


def cloud_system(base_system):
    """云端模式该用哪套 system。"""
    if not _PROMPT_MODE or _PROMPT_MODE.lower() in ("asmr", "default"):
        return CLOUD_SYSTEM_ASMR
    if _PROMPT_MODE.lower() in ("plain", "off", "none"):
        return base_system
    # 用户自定义：原样用，术语表照旧补在后面
    return _PROMPT_MODE + _builtin_prompt()


def load_glossary(stem):
    """读术语表，返回 [{"src","dst","info"}, ...]。

    ★ v1.30.6（借鉴 GalTransl 的 GPT 字典 / Sakura 的术语表格式）：
      一行三列用 **TAB** 分隔：`日文<TAB>中文<TAB>解释(可省)`
      解释里写角色设定（`name, girl, teacher`），模型才会选对「她/老师」。
      老格式（一行几个词、逗号分隔、无译文）仍然支持 —— 那种按
      「专有名词必须原样保留」处理。
    """
    terms = []
    seen = set()
    for name in (f"hotwords_{stem}.txt", "hotwords.txt"):
        p = os.path.join(".", name)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8-sig") as f:
                for ln in f:
                    ln = ln.rstrip("\r\n")
                    if not ln.strip() or ln.lstrip().startswith("#"):
                        continue
                    if "\t" in ln:
                        cols = [c.strip() for c in ln.split("\t")]
                        src = cols[0]
                        dst = cols[1] if len(cols) > 1 else ""
                        info = cols[2] if len(cols) > 2 else ""
                        if src and src not in seen:
                            seen.add(src)
                            terms.append({"src": src, "dst": dst, "info": info})
                    else:
                        for w in ln.replace("，", ",").split(","):
                            w = w.strip()
                            if w and w not in seen:
                                seen.add(w)
                                terms.append({"src": w, "dst": "", "info": ""})
        except OSError:
            pass
    return terms


def _glossary_prompt(text, terms):
    """只把**当前这句日文里出现的**术语拼进 prompt（按句注入）。

    ★ 全局注入的问题：几百个词每次都塞，既吃 token 又干扰模型
      （无关的人名会诱发「擅自补主语」）。实测按句过滤后 prompt 短很多，
      而命中的词反而更受重视。
    """
    if not terms:
        return ""
    hit = []
    for t in terms:
        src = t.get("src") or ""
        if src and src in text:
            hit.append(t)
    if not hit:
        return ""
    pairs, plain = [], []
    for t in hit:
        src, dst, info = t["src"], t.get("dst") or "", t.get("info") or ""
        if dst:
            pairs.append(f"{src}->{dst}" + (f" #{info}" if info else ""))
        else:
            plain.append(src)
    out = ""
    if pairs:
        out += ("\n术语表（按对应关系翻译，保持译名一致）：\n"
                + "\n".join(pairs))
    if plain:
        out += ("\n专有名词（必须原样保留，不要意译）：" + "、".join(plain))
    return out


class _RemoteDown(Exception):
    """云端端点暂时不可用（超时 / 5xx / 429），触发降级计数。"""


def _chat_url():
    """把用户填的 base 拼成完整的 chat/completions 地址。

    用户常填三种写法，都要能用：
      https://api.deepseek.com
      https://api.deepseek.com/v1
      https://api.deepseek.com/v1/chat/completions
    """
    b = _ENDPOINT.rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    if b.endswith("/v1"):
        return b + "/chat/completions"
    return b + "/v1/chat/completions"


# ── Gemini 安全阈值（D2，2026-12-10）────────────────────────
#
# 开关 ASMR_GEMINI_UNSAFE（默认 1）。只作用于 Gemini 端点：当前云端走的是
# 通用 OpenAI 兼容协议（DeepSeek / 国模都是这条路），代码里没有独立的
# Gemini 分支；当用户把 base 填成 generativelanguage.googleapis.com（或
# model 名以 gemini 开头）时才在请求体里追加 safetySettings，四类阈值
# 全部 BLOCK_NONE。其它端点的 payload 一个字段都不加 —— 不动 DeepSeek/国模。
_GEMINI_UNSAFE = os.environ.get("ASMR_GEMINI_UNSAFE", "1").strip() != "0"
_GEMINI_HARM = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
)


def _is_gemini_endpoint():
    """base 或 model 指向 Gemini 时返回 True。"""
    b = (_ENDPOINT or "").lower()
    m = (_LLM_MODEL or "").lower()
    return ("generativelanguage" in b or b.endswith("/v1beta/openai")
            or m.startswith("gemini"))


def _gemini_safety(payload):
    """Gemini 分支：四类 safety 阈值设 BLOCK_NONE（开关关闭时不动）。"""
    if _GEMINI_UNSAFE and _is_gemini_endpoint():
        payload["safetySettings"] = [
            {"category": c, "threshold": "BLOCK_NONE"} for c in _GEMINI_HARM
        ]
    return payload


def _remote_chat_inner(system, text, temp, max_tokens=320, _retried=False):
    """走外部 OpenAI 兼容端点翻译一句。

    ★ 与本地 llama-server 的差别：必须带 model 字段（本地那份忽略它）；
      不带 stop / cache_prompt（llama.cpp 私有参数）；不挂 LoRA。
    ★ 失败分类决定要不要降级：
      · 401/403 → 配置错（key 无效），抛普通异常让整步失败，用户去改设置
      · 400     → 多半是内容审核，单句失败，不降级
      · 429/5xx/超时/连不上 → _RemoteDown，累计到阈值后切本地
    """
    payload = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if _LLM_MODEL:
        payload["model"] = _LLM_MODEL
    _gemini_safety(payload)
    headers = {"Content-Type": "application/json"}
    if _LLM_KEY:
        headers["Authorization"] = "Bearer " + _LLM_KEY.strip()
    req = urllib.request.Request(
        _chat_url(),
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = (e.read() or b"").decode("utf-8", "ignore")[:200]
        except Exception:
            pass
        if e.code in (401, 403):
            # 一些服务商把瞬时限流也报成 401，先隔 1 秒重试一次再判死
            if not _retried:
                time.sleep(1.0)
                return _remote_chat(system, text, temp, max_tokens, True)
            raise RuntimeError(
                "云端拒绝访问（HTTP %d）：API Key 无效或无权限。%s" % (e.code, body))
        if e.code == 400:
            raise RuntimeError("云端拒绝该句（HTTP 400）：%s" % body)
        raise _RemoteDown("HTTP %d %s" % (e.code, body))
    except Exception as e:
        raise _RemoteDown("%s: %s" % (type(e).__name__, e))
    try:
        return d["choices"][0]["message"]["content"]
    except Exception:
        raise _RemoteDown("返回格式不认识：%s" % str(d)[:120])


def _remote_chat(system, text, temp, max_tokens=320, _retried=False,
                 stage="single"):
    """C3 薄包装：记录每次云端调用的 ms / 字符数，行为不变（失败原样抛出）。"""
    _t0 = time.time()
    try:
        resp = _remote_chat_inner(system, text, temp, max_tokens, _retried)
    except Exception as e:
        _req_log(stage, _t0, len(system) + len(text), "", False,
                 "%s: %s" % (type(e).__name__, e))
        raise
    _req_log(stage, _t0, len(system) + len(text), resp, True)
    return resp


_FAIL_LOCK = None           # 懒建 threading.Lock（并发预取会同时进来）


def _note_remote_fail(msg):
    """累计云端失败；到阈值就拉起本地模型继续，不让整批任务断掉。

    ★ 并发预取会同时有多句失败，这里必须加锁：否则几个线程同时看到
      「超过阈值」，每个都去拉起本地 llama-server，各自抢一个端口。
    ★ 打印放在锁外，避免持锁时做慢 I/O。
    """
    global _REMOTE_FAILS, _ENDPOINT, _FAIL_LOCK
    if _FAIL_LOCK is None:
        import threading
        _FAIL_LOCK = threading.Lock()
    with _FAIL_LOCK:
        _REMOTE_FAILS += 1
        _n = _REMOTE_FAILS
        _switch = (_n >= _REMOTE_MAX_FAILS) and bool(_ENDPOINT)
        if _switch:
            _ENDPOINT = ""
    print("  [云端] 第 %d/%d 次失败：%s"
          % (_n, _REMOTE_MAX_FAILS, msg[:120]), flush=True)
    if not _switch:
        return
    print("  [云端] 连续失败，切换到本地模型继续…", flush=True)
    if _ENSURE_LOCAL is not None:
        try:
            _ENSURE_LOCAL()
            print("  [云端] 本地模型已就绪，后续句子走本地", flush=True)
        except Exception as e:
            print("  [云端] 本地回退也失败：%s: %s" % (type(e).__name__, e),
                  flush=True)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def pick_device():
    """兼容模式：优先【非 NVIDIA】的 Vulkan 设备，NVIDIA 只作兜底；都不满足 → CPU。

    【为什么不吃 N 卡（2026-10-20 定）】
      用户原话：「我选了兼容模式，这里为什么还是 5070？兼容模式不应该是
      工作在显存不足 6G 的 N 卡、非 N 独显和核显吗？」。
      对：兼容模式的定位就是「不吃 N 卡」—— 显存留给别的 GPU 任务。
      原来的策略是「谁显存多用谁」，在有 5070 的机器上兼容模式照样把
      模型塞进 5070，和模式说明自相矛盾。

    【为什么还留着 NVIDIA 兜底】
      纯 N 卡且没有核显的机器（不少台式机）上，如果硬性排除 N 卡，
      就只剩 CPU，翻译会慢到没法用。所以顺序是：
        非 N 独显 → 核显 → N 卡（兜底）→ CPU

    显存安全空间（沿用 v1.21 规则）：
      · 1.8B 模型约 1.8 GB（权重 + 上下文），另留 1 GB 余量。
      · 核显共享系统内存，同样要求 ≥ 2.5 GB 空闲。
    """
    # ★ v1.40.10：界面上的「运行设备」下拉可以让用户自己指定。
    #   传 "none" / "cpu" 走 CPU；传 "Vulkan0" / "Vulkan1" 直接用它；
    #   传 "Vulkan1|AMD Radeon(TM) Graphics" 时只取竖线前那段。
    #   留空 = 按下文的自动策略挑（非 N 独显 → 核显 → N 卡 → CPU）。
    _forced = os.environ.get("ASMR_LLAMA_DEVICE", "").strip()
    if _forced:
        _dev = _forced.split("|", 1)[0].strip()
        if _dev.lower() in ("none", "cpu", "0"):
            print("[设备] 用户指定：CPU（不用 Vulkan）", flush=True)
            return "none", "CPU"
        _nm = ""
        try:
            _o = subprocess.run(
                [LLAMA, "--list-devices"],
                capture_output=True, text=True, timeout=60, cwd=".",
            )
            for _line in _o.stdout.splitlines():
                _t = _line.strip()
                if _t.lower().startswith(_dev.lower() + ":"):
                    _nm = _t.split(":", 1)[1].split("(")[0].strip()
                    break
        except Exception:
            pass
        print(f"[设备] 用户指定：{_dev} {_nm}".rstrip(), flush=True)
        return _dev, (_nm or _dev)

    # ★ 2026-12-10：E2B(Gemma) 默认走 CPU。
    #   实测 Vulkan（含核显、甚至 N 卡走 Vulkan）全面比 CPU 慢：
    #   CPU 1043ms/句 vs 5070-Vulkan 2372ms vs 核显 3099ms。把 E2B 塞核显
    #   会拖到 12+ 分钟。只有用户在界面「运行设备」显式指定（ASMR_LLAMA_DEVICE）
    #   或多设备测速结论（ASMR_BENCH_DEVICE）明确选了 Vulkan 时才用 GPU。
    if _GEMMA:
        _bench = os.environ.get("ASMR_BENCH_DEVICE", "").strip()
        if _bench and _bench.lower() not in ("none", "cpu", "0"):
            print(f"[设备] E2B 按测速结论用 {_bench}", flush=True)
            return _bench.split("|", 1)[0].strip(), _bench
        print("[设备] E2B 默认走 CPU（Vulkan 实测更慢；要用显卡请在界面手动指定）", flush=True)
        return "none", "CPU"

    # 1.8B 模型约 1.8 GB（权重+上下文），再留约 1 GB 余量。
    DISCRETE_MIN_FREE_MIB = 2560
    INTEGRATED_MIN_FREE_MIB = 2560

    try:
        out = subprocess.run(
            [LLAMA, "--list-devices"],
            capture_output=True, text=True, timeout=60, cwd=".",
        )
        devices = []
        for line in out.stdout.splitlines():
            t = line.strip()
            if not t.startswith("Vulkan"):
                continue
            idx, rest = t.split(":", 1)
            name = rest.split("(")[0].strip()
            m = re.search(r"\((\d+) MiB,\s*(\d+) MiB free\)", rest)
            total = int(m.group(1)) if m else 0
            free = int(m.group(2)) if m else 0
            devices.append((idx, name, total, free))
    except Exception:
        devices = []

    if not devices:
        return "none", "CPU"

    # 核显 / 独显判定：先看名字里的强力信号，名字没信号再看显存大小。
    #
    #   【为什么不只看名字（千问评审 2026-10-20 指出）】
    #     纯关键词会漏判两类真实型号：
    #       · "AMD Radeon 780M"      —— 核显，但名字里既没 RX 也没 Graphics
    #       · "Intel Iris Xe MAX"    —— 独显，但命中 "iris" 会被当成核显
    #     所以加了白名单，并用显存兜底：核显报的是【共享内存】，
    #     total 常常上万 MiB（这台机器核显报 32147 MiB），独显是实打实的容量。
    #
    #   【为什么不直接用千问的「total < 8192 就是独显」】
    #     8 GB 内存的机器，核显可能只报 4~8 GB → 会被误判成独显。
    #     反过来「核显一定报得很大」也不成立。所以显存只在名字没命中时兜底。
    # ★ v1.5：E2B（3.4 GB）在核显上比纯 CPU 还慢 —— 核显是共享系统内存、
    #   带宽低，3.4 GB 权重每步都要跨总线搬。实测（本机 Radeon 780M + Ryzen 7 7700）：
    #     纯 CPU 8 线程  0.85 s/句
    #     Vulkan 核显    1.53 s/句   ← 慢 80%
    #   所以这版模型直接走 CPU，不再测速、不再往核显塞。有独显且想用 GPU 的，
    #   在界面「运行设备」里手选即可（N 卡实测 0.07 s/句，快一个数量级）。
    # ★ 2026-12-09 改：E2B 不再「硬跳过、直接回 CPU」。
    #   旧逻辑是 v1.5 写的（本机核显 1.53 s/句 vs CPU 0.85 s/句），
    #   但它把「N 卡独显 / A 卡独显」也一并挡掉了 —— 用户三次指出
    #   兼容模式的真实用户就是「跑不动全量/精简的 N 卡、A 卡、核显」。
    #   现在改成正常参与下面的自动策略，再由【多设备测速】裁决：
    #   测出谁快就用谁，并弹窗提醒用户（用户 2026-12-09 拍板的设计）。

    def integrated(name: str, total: int) -> bool:
        low = name.lower()
        # ① 独显强力信号（放在最前，先排除）
        if any(
            k in low
            for k in (
                "rx ", "rx(", "radeon pro", "arc a", "arc b", "arc(tm) a", "arc(tm) b",
                "xe max", "quadro", "geforce", "rtx", "tesla",
            )
        ):
            return False
        # ② 核显强力信号
        if any(
            k in low
            for k in (
                "uhd graphics", "iris", "vega", "radeon(tm) graphics", "radeon graphics",
                "780m", "760m", "740m", "680m", "660m",
            )
        ):
            return True
        # ③ 名字没信号 → 看显存：共享内存才可能报到 16 GB 以上
        return total > 16384

    def nvidia(name: str) -> bool:
        low = name.lower()
        return any(k in low for k in ("nvidia", "geforce", "rtx", "quadro", "tesla"))

    non_nvidia = [d for d in devices if not nvidia(d[1])]

    # 1) 非 N 卡独显（AMD / Intel Arc）—— 独显算力远高于核显，优先用
    #
    #    【顺序为什么是独显在前（2026-10-20 用户纠正）】
    #    用户原话：「如果是 AMD 独显或者 intel 独显这些，还是优先选用独显的」。
    #    之前把核显排第一，本意是「不跟 N 卡抢显存」，但在【AMD / Intel
    #    独显】的机器上就变成了「放着独显不用，让核显慢慢跑」，明显不对。
    #    所以只有「N 卡 vs 核显」的场合才偏向核显；同样是独显，
    #    非 N 的独显该排在核显前面。
    for idx, name, total, free in non_nvidia:
        if not integrated(name, total) and free >= DISCRETE_MIN_FREE_MIB:
            return idx, name
    # 2) 核显（非 N 卡里找）：共享内存够就用
    for idx, name, total, free in non_nvidia:
        if integrated(name, total) and free >= INTEGRATED_MIN_FREE_MIB:
            return idx, name
    # 3) 兜底：这台机器没有非 N 的 Vulkan 设备，只能借 N 卡（总比 CPU 快）
    #
    #    这里要打一行日志：走到这条分支时，界面上「兼容模式 + <N 卡型号>
    #    Vulkan 加速中」看起来很像 bug（用户会问「我不是选了兼容模式吗」），
    #    其实只是这台机器没有核显可用。日志里写清原因，省得以后反复排查。
    for idx, name, _total, free in devices:
        if free >= DISCRETE_MIN_FREE_MIB:
            print(
                f"[设备] 没有找到核显/非 N 卡 Vulkan 设备，"
                f"兼容模式借用 {name}（Vulkan）运行",
                flush=True,
            )
            return idx, name
    # 4) CPU
    print(
        "[设备] 没有可用的 Vulkan 设备（或空闲显存不足），兼容模式用 CPU 运行",
        flush=True,
    )
    return "none", "CPU"


def wait_health(port, timeout=120, proc=None):
    deadline = time.time() + timeout
    while time.time() < deadline:
        # llama-server 已经退出（设备不兼容 / 显存不够 / 老驱动的 Vulkan 起不来），
        # 不必再空等到 timeout：这里直接判失败，交给上层回退 CPU 重试。
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False
def translate(port, text, glossary, bump=0.0, ctx=None, pre_map=None):
    """翻译一句。★ v1.28.5：内部重试 3 次，绝不返回空。

    以前这里只请求一次：超时 / 返回空串就一路抛到上层，上层直接
    `continue` 丢掉 —— 用户看到的就是「有些话根本没翻译、整条不见了」。
    现在改成 3 次重试（间隔递增），仍然失败就抛异常，由上层汇总报错，
    不再悄悄留下一句日文或干脆删掉。

    ★ v1.30.4：新增「循环退化」重试（用户反馈「偶尔一两句不断重复」）。
    检到 _is_runaway 就换更高温度重来；3 次都退化，就取最短的那次
    再做收尾压缩（宁可短，也不要把同一句刷屏交给用户）。bump 用于
    上层发现「与上一句完全相同」时强制换温度。

    ★ P0/P1 B4/B5（2026-12-10）：
      · B4 长度比双阈值守门（ASMR_TR_GUARD，默认 0）：<0.35 判丢成分、
        >3.0 判灌水，`[守门]` 只记录并允许重试一次，不改文本。
      · B5 失败降级（ASMR_TR_KEEP_FAILED，默认 1）：3 次重试失败后
        保留日文原文并记账 `[失败保原文]`，不再直接 raise；整份文件的
        失败率 >50% 时由 main() 统一 raise（至少 3 句才判，避免 1 句
        必失败测试被误判）。
    """
    last = "未知错误"
    best = ""
    guard_retried = False
    # ★ v1.30.6（借鉴 GalTransl 译前字典）：送进模型前先把日文里的
    #   口齿不清/多写法统一掉；字幕里保留的仍是日文原文。
    send = apply_pre(text, pre_map) if pre_map else text
    send = _ono_pre(send)
    for attempt in range(3):
        try:
            temp = min(0.9, 0.1 + bump + 0.2 * attempt)
            raw = _translate_once(port, send, glossary, temp=temp, ctx=ctx)
            if raw:
                # ★ v1.30.6 质量自检：
                #   kana = 原样吐回日文、empty = 空译文 —— 这两种必须重试，
                #   否则用户会看到一句日文或一段空白字幕。
                #   long（比原文长 2.2 倍）只当参考，不作废：中文偶尔确实
                #   比日文长（「ちょっと」→「稍微等一下嘛」），判死会误伤。
                bad = [i for i in _quality_issues(raw, text) if i in ("kana", "empty")]
                if bad:
                    last = "质量自检未过：" + ",".join(bad)
                    time.sleep(0.3)
                    continue
                # ★ 必须在【压缩前】判退化：压缩会把 300 字的刷屏压成 2 句，
                #   之后就看不出来了（v1.30.4）。
                if not _is_runaway(raw, text):
                    zh = _collapse_repeats(raw)
                    # ★ B4：长度比守门（只记录，可重试一次，绝不改文本）
                    if _TR_GUARD and not guard_retried:
                        _g = _length_guard(zh, text)
                        if _g:
                            guard_retried = True
                            _stats_add("guard")
                            print("  [守门] %s（重试一次）" % _g, flush=True)
                            last = "守门：" + _g
                            continue
                    elif _TR_GUARD:
                        _g = _length_guard(zh, text)
                        if _g:
                            _stats_add("guard")
                            print("  [守门] %s（只记录）" % _g, flush=True)
                    _stats_add("calls")
                    _glossary_check(text, zh, glossary)
                    return zh
                last = "译文循环退化"
                if not best or len(raw) < len(best):
                    best = raw
        except _RemoteDown as e:
            last = "云端不可用：%s" % e
            _note_remote_fail(str(e))
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(0.4 * (attempt + 1))
    if best:
        print(f"  [退化] 3 次都重复，取最短一次并压缩：{best[:30]}…", flush=True)
        _stats_add("calls")
        return _collapse_repeats(best, max_repeat=1)
    # ★ B5：默认「保留原文 + 记账」，不再把异常抛给逐句循环。
    _stats_add("calls")
    if _TR_KEEP_FAILED:
        _stats_add("kept")
        print("  [失败保原文] %s（%s）" % ((text or "")[:40], last), flush=True)
        return text
    raise RuntimeError(last)

_PUNCT = " ~～、,，？?！!…。"


def _collapse_repeats(s, max_repeat=2):
    """收缩连续重复的同一片段（v1.30.3 引入，v1.30.4 加强）。

    ★ 真实问题（用户实测指出）：一句里出现「嘿嘿~ 嘿嘿~ 嘿嘿~ …」20 多次，
      以及「会一直在一起吗？会一直在一起吗？会一直在一起吗？」整句刷屏。
    根因有两层：ASR 侧日语原文本就重复（喘气/舔舐），翻译模型忠于原文
    逐个音节翻成中文 → 中文里重复膨胀；另有小模型的循环退化。

    字幕不需要把每个音节都写出来：写到 2 次就够，20 多次会把一行撑爆。

    v1.30.4 的两处修正：
      ① 单元上限 6 → 10：整句重复常常是 7~10 字的完整句子。
      ② 数重复时忽略尾部标点（「别说那种话啦，」×2 + 「别说那种话啦」）
         —— 旧逻辑要求一字不差，最后一条没有逗号就数不到 3 次，
         于是整句原样留着。现在按「去掉尾部标点后相同」来数。
    只认完全相同的核心串，不做模糊匹配，避免误伤正常语句。
    """
    if not s:
        return s

    def core(x):
        return x.rstrip(_PUNCT)

    out = s
    for unit_len in range(10, 0, -1):
        i = 0
        res = []
        n_out = len(out)
        while i < n_out:
            if i + unit_len > n_out:
                res.append(out[i:])
                break
            unit = out[i:i + unit_len]
            cu = core(unit)
            if not cu:
                res.append(unit)
                i += unit_len
                continue
            k = 1
            j = i + unit_len
            while j < n_out:
                if core(out[j:j + unit_len]) == cu:
                    k += 1
                    j += unit_len
                else:
                    break
            if k >= 3:
                sep = unit[len(cu):]
                if sep:
                    res.append(sep.join([cu] * max_repeat) + sep)
                else:
                    res.append(cu * max_repeat)
                i = j
            else:
                res.append(unit)
                i += unit_len
        out = "".join(res)
    return out.strip().rstrip("，、, ~～")


def _max_run(x, min_unit=4):
    """最长连续重复：(次数 k, 单元长度 u)。只看 ≥min_unit 字的单元，忽略尾部标点。"""
    n = len(x)
    best_k, best_u = 1, 0
    for u in range(min_unit, n // 2 + 1):
        i = 0
        while i + 2 * u <= n:
            blk = x[i:i + u].rstrip(" ~～、,，？?！!…。")
            k = 1
            while (i + (k + 1) * u <= n
                   and x[i + k * u:i + (k + 1) * u].rstrip(" ~～、,，？!…。") == blk):
                k += 1
            if k >= 2 and k > best_k:
                best_k, best_u = k, u
            i += k * u if k >= 2 else 1
    return best_k, best_u


def _is_runaway(zh, src=""):
    """判断译文是否「循环退化」——即刷屏式重复（v1.30.4-p2）。

    ★ A/B 实测教训（两次，共 324 条真实输出）：
      ① 第一版「只要重复就算退化」把 9/12 条**忠实翻译**误判了 —— 原文本来
         就是「だめ、だめ…」14 遍，中文照译「不行，不行…」是对的。
         而且 --repeat-penalty 1.1 前后都是 9/12，说明惩罚参数只能治真循环，
         治不了「原文就重复」→ 判据必须【相对原文】。
      ② 第二版用「译文/原文 ≥ N 倍」当闸口，但**原文一长比例就上不去**：
         实测用户截图那种「嘛..真的是的..真的是的..×28」（4 字单元）在
         原文 90 字时比例只有 1.96，两道闸都放行 → 漏判。
      ③ 现在改成**先看原文有没有重复**，不再靠比例赌：
         · 原文自己连刷 ≥3 次（だめ×12、ずっと一緒×3）→ 译文重复是忠实的，不判；
         · 原文不重复、译文却把某个 ≥4 字片段连刷 ≥3 次且占全句 ≥55% → 判退化。
      离线验证：312 条真实模型输出里只命中 1 条（「やめて×12 → 停×33」，
      确实该判），300 条 1027 真实台词 0 误判；9 条合成用例 9/9 判对。
      注意：即使不判退化，_collapse_repeats 也会把连续 ≥3 次压成 2 次，是最后兜底。
    """
    s = (zh or "").strip()
    n = len(s)
    if n < 12:
        return False
    sl = len((src or "").strip())
    # ① 长度失控（译文 > 原文 6 倍；日译中正常 0.5~1.2 倍）
    if sl >= 4 and n / sl >= 6.0:
        return True
    # ② 原文自己就在重复 → 译文的重复是忠实的，交给 _collapse_repeats 收敛
    if src and _max_run(src.strip())[0] >= 3:
        return False
    # ③ 原文不重复，译文却连刷 ≥3 次且占全句一半以上
    k, u = _max_run(s)
    if k >= 3 and k * u >= max(12, int(n * 0.55)):
        return True
    return False


def _sanitize_zh(s):
    """切掉译文的控制串尾巴（v1.30.2）。

    LoRA 的回合结束符是 hy 模板的私有 token，llama-server 的采样器
    不一定把它登记成停止词 → 偶发漏出「<|...」或全角变体「＜｜...」。
    日译中字幕里任何 < ／ ＜ 之后都不会是正文，从第一个出现处切掉。
    """
    s = (s or "").strip()
    cut = len(s)
    for mark in ("<", "＜"):
        k = s.find(mark)
        if 0 <= k < cut:
            cut = k
    return s[:cut].strip()


# ── v1.30.4：挂 LoRA 时必须用训练时的模板 ──
#
# 训练脚本 `_lora/train_lora.py` 里是手写 hy 模板：
#   BOS + SYSTEM + <|hy_place▁holder▁no▁3｜> + <|hy_User｜> + 日文 + <|hy_Assistant｜>
# 而 llama-server 的 /v1/chat/completions 会套它自己那份 chat 模板——两者
# 对不上时，挂 LoRA 的模型会吐 `<|<|<|…` 占位符刷屏（实测每句 320 token、
# 10.8 秒，全是垃圾）。改成直接发 /completion 原始 prompt 就正常了：
# 每句 0.24~0.68 秒、24 tok/s，与不挂 LoRA 持平。
_HY_BOS = "<|hy_begin▁of▁sentence｜>"
_HY_SYS_END = "<|hy_place▁holder▁no▁3｜>"
_HY_TURN_END = "<|hy_place▁holder▁no▁2｜>"
_HY_USER = "<|hy_User｜>"
_HY_ASSIST = "<|hy_Assistant｜>"

# ★ v1.30.6（借鉴 GalTransl multiTurn / Sakura 上下文）：把前 N 句的
#   「日文 → 中文」当成对话历史一起喂进去，模型才知道「他/她」指谁、
#   省略的主语是什么。设 ASMR_TRANSLATE_CTX=0 可关闭。
# ★ 默认 0（关闭）：2026-11-21 实测，注入上文会让 system 每句都变，
#   llama.cpp 的前缀缓存全废 → 翻译从 80.9 段/分掉到 25.3 段/分（3.2 倍慢），
#   而 sim 只差 -0.0075（噪声级）。人称确实有修正（「我也没有拒绝权」→
#   「你也没有拒绝权」），但代价太大。想要可以设 ASMR_TRANSLATE_CTX=8 打开。
_CTX_N = int(os.environ.get("ASMR_TRANSLATE_CTX", "0") or 0)
# 上下文注入方式：
#   "hint"（默认）= 把上一句「日文 → 中文」写进 system，仍是单轮 —— 实测
#           多轮对话格式会让这个 1.8B + LoRA 严重跑偏（40 句 A/B：
#           sim 0.4653→0.4040，per-句 11 好 25 差，还慢 2.5 倍）。
#           原因是 LoRA 只在单轮格式上训过，没见过多轮历史。
#   "turns" = 拼成多轮对话（GalTransl 的做法），本模型不适用，留作实验。
_CTX_STYLE = os.environ.get("ASMR_TRANSLATE_CTX_STYLE", "hint").strip().lower()

# ★ v1.30.6（借鉴 GalTransl 自动化找错）：译文质量自检。
#   1) 残留日文：译文里还有平假名/片假名 = 这句根本没翻
#      （实测 Hy-MT2 偶尔原样吐回日文，且非空，旧逻辑查不出来）
#   2) 超长：中文一般比日文短，译文比原文长 2.2 倍以上多半是
#      模型开始自我解释 / 把生词注释也吐出来了
_KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")


def _quality_issues(zh, ja):
    """返回问题代码列表；空列表表示通过。"""
    out = []
    core = (zh or "").strip(_PUNCT + " \t")
    if not core:
        out.append("empty")
    if _KANA.search(zh or ""):
        out.append("kana")
    if ja and core and len(core) > max(12, len(ja) * 2.2):
        out.append("long")
    return out


def _raw_completion_inner(port, system, text, temp, ctx=None):
    """按训练时的 hy 模板发原始 prompt（不带 chat 模板）。

    ★ v1.30.6：ctx 是前 N 句的 (日文, 中文) 列表，按训练时的多轮格式
    拼在 system 之后 —— 这就是「上下文翻译」，让它知道前文在说什么。
    """
    if _GEMMA:
        # ★ v1.5：Gemma-4 的规范模板。绝不能用 /v1/chat/completions ——
        #   它会掉进 thinking 通道出不来，输出全在 reasoning_content 里、
        #   content 恒空、跑到 max_tokens 才停。手拼 <|turn> 就正常。
        _p = [f"<|turn>system\n{system}<turn|>\n"]
        for cja, czh in ((ctx or ()) if _CTX_STYLE == "turns" else ()):
            _p.append(f"<|turn>user\n{cja}<turn|>\n<|turn>model\n{czh}<turn|>\n")
        _p.append(f"<|turn>user\n{text}<turn|>\n<|turn>model\n")
        prompt = "".join(_p)
        stop = ["<turn|>", "<|turn>"]
    else:
        parts = [f"{_HY_BOS}{system}{_HY_SYS_END}"]
        for cja, czh in ((ctx or ()) if _CTX_STYLE == "turns" else ()):
            parts.append(f"{_HY_USER}{cja}{_HY_ASSIST}{czh}{_HY_TURN_END}")
        parts.append(f"{_HY_USER}{text}{_HY_ASSIST}")
        prompt = "".join(parts)
        stop = [_HY_TURN_END, "<|hy_", "＜｜"]
    payload = {
        "prompt": prompt,
        "temperature": temp,
        # ★ v1.28.5：128 对长句会被硬截断（译文半截但不为空，更隐蔽）
        "n_predict": 320,
        "stop": stop,
        "stream": False,
        # ★ 同一条 system 前缀会被 llama.cpp 缓存，实测省掉一半时间
        #   （4.46 s → 2.19 s / 5 句）
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    return d.get("content", "")


def _raw_completion(port, system, text, temp, ctx=None, stage="single"):
    """C3 薄包装：本地 llama-server 的原始 prompt 调用，行为不变。"""
    _t0 = time.time()
    try:
        resp = _raw_completion_inner(port, system, text, temp, ctx)
    except Exception as e:
        _req_log(stage, _t0, len(system) + len(text), "", False,
                 "%s: %s" % (type(e).__name__, e))
        raise
    _req_log(stage, _t0, len(system) + len(text), resp, True)
    return resp


def _batch_prompt(n):
    """批量指令。★ 实测（2026-11-30，SubtitleEditforAndroid 的 gemma 批量翻法）：
    一次给 8 句、带序号、要求逐行输出，比逐句翻更稳 —— 模型能看到整段的
    语气和指代，被动/主动不会漂。代价是解析要严格，少一行就整块回退逐句。"""
    return ("\n这次给你 %d 行日文，每行前面有序号。请把每一行都翻译成自然的"
            "中文口语，严格按「[序号] 译文」的格式逐行输出，行数必须和输入"
            "一样多，不要合并、不要漏行、不要加解释。" % n)


def _translate_batch(texts, glossary, ctx, temp=0.1):
    """一次请求翻完一整块。返回与 texts 等长的 list；解析不齐返回 None。"""
    if not _ENDPOINT or not texts:
        return None
    system = cloud_system(SYSTEM + _builtin_prompt())
    system += _glossary_prompt(" ".join(texts), glossary)
    if ctx and _CTX_STYLE != "turns":
        ja0, zh0 = ctx[-1]
        if ja0 and zh0:
            system += ("\n上一句（仅供理解上下文，不要重复它的内容）："
                       + ja0[:60] + " → " + zh0[:60])
    system += _batch_prompt(len(texts))
    body = "<start>\n" + "\n".join(
        "[%d] %s" % (i + 1, _ono_pre(t)) for i, t in enumerate(texts)) + "\n<end>"
    raw = _remote_chat(system, body, temp,
                       max_tokens=min(4000, 160 + 140 * len(texts)),
                       stage="batch")
    got = {}
    for ln in (raw or "").splitlines():
        m = re.match(r"\s*\[?(\d{1,3})\]?[.、:：]?\s*(.*)$", ln)
        if not m:
            continue
        k = int(m.group(1))
        v = _sanitize_zh(m.group(2).strip())
        if 1 <= k <= len(texts) and v:
            got[k] = v
    if len(got) != len(texts):
        return None
    return [got[i + 1] for i in range(len(texts))]


def _translate_once(port, text, glossary, temp=0.1, ctx=None):
    _base_sys = SYSTEM + _builtin_prompt()
    system = cloud_system(_base_sys) if _ENDPOINT else _base_sys
    # ★ v1.30.6：术语按句注入（只注入这句话里出现的词）
    system += _glossary_prompt(text, glossary)
    # ★ v1.30.6：上下文参考（默认只给上一句，单轮格式，实测比多轮稳）
    if ctx and _CTX_STYLE != "turns":
        ja0, zh0 = ctx[-1]
        if ja0 and zh0:
            system += ("\n上一句（仅供理解上下文，不要重复它的内容）："
                       + ja0[:60] + " → " + zh0[:60])
    # ★ B6（P0/P1）：只有长句才要求三段式（初始译文 / 问题 / 重写），
    #   短句加这层只会拖慢且容易被模型当成正文。
    _reflect = bool(_TR_REFLECT and len(text) >= _TR_REFLECT_MINLEN)
    if _reflect:
        system += _reflect_prompt()
    if _ENDPOINT:
        # 云端模式：不挂 LoRA、不走 hy 模板，直接用 chat 格式
        raw = _remote_chat(system, text, temp)
    elif LORA_PATH or _GEMMA:
        # 挂 LoRA（hy）或 gemma：都走手写模板（否则输出退化，见上面的说明）
        raw = _raw_completion(port, system, text, temp, ctx=ctx)
    else:
        payload = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
            "temperature": temp,
            # ★ v1.28.5：128 对长句会被硬截断（译文半截但不为空，更隐蔽）
            "max_tokens": 320,
            "stream": False,
        }
        if LORA_PATH:
            # 双保险：让采样器在私有模板 token 前就停（server 认字面串）
            payload["stop"] = ["<|hy_", "＜｜"]
        # ★ C3：本地 chat 路径也记请求日志
        _t0 = time.time()
        _prompt_chars = len(system) + len(text)
        _raw = ""
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            _raw = d["choices"][0]["message"]["content"]
        except Exception as e:
            _req_log("single", _t0, _prompt_chars, "", False,
                     "%s: %s" % (type(e).__name__, e))
            raise
        _req_log("single", _t0, _prompt_chars, _raw, True)
        raw = _raw
    if _reflect:
        raw = _parse_reflect(raw)
    return _sanitize_zh(raw)

# ════════════════════════════════════════════════════════════════
# ★ P0/P1 B 组（2026-12-10）：翻译契约与守门
#   B1 分块 JSON 契约   B2 键集合校验   B3 行数校验   B4 长度比守门
#   B5 失败降级         B6 反思三段式   B7 术语按块命中 + 回查
#   C1 @@PJ@@ 进度行    C3 请求日志
#   全部由环境变量开关控制；分块开关都关时逐句路径与改动前完全一致。
# ════════════════════════════════════════════════════════════════
# 2026-12-10 实测（4 部素材、本机 CPU）：块 JSON 比逐句快 38%~82%，
# 丢行率 ≤0.8%（补上逐对容错后 ≤0.4%），故默认改为开；ASMR_TR_JSON=0 回退。
_TR_JSON = os.environ.get("ASMR_TR_JSON", "1").strip() != "0"
_TR_LINE_CHECK = os.environ.get("ASMR_TR_LINE_CHECK", "0").strip() == "1"
_TR_GUARD = os.environ.get("ASMR_TR_GUARD", "0").strip() == "1"
_GUARD_LOW, _GUARD_HIGH = 0.35, 3.0
_TR_KEEP_FAILED = os.environ.get("ASMR_TR_KEEP_FAILED", "1").strip() != "0"
_FAIL_RATE_RAISE = 0.5
_FAIL_RATE_MIN_CALLS = 3      # 少于 3 句不判失败率（避免单句必失败测试被 raise）
_TR_STRICT = os.environ.get("ASMR_TR_STRICT", "0").strip()
_TR_REFLECT = os.environ.get("ASMR_TR_REFLECT", "0").strip() == "1"
try:
    _TR_REFLECT_MINLEN = max(
        1, int(os.environ.get("ASMR_TR_REFLECT_MINLEN", "40") or 40))
except ValueError:
    _TR_REFLECT_MINLEN = 40
_TR_GLOSSARY_BLOCK = os.environ.get("ASMR_TR_GLOSSARY_BLOCK", "1").strip() != "0"
_PROGRESS_JSON = os.environ.get("ASMR_PROGRESS_JSON", "1").strip() != "0"
_REQ_LOG = os.environ.get("ASMR_REQ_LOG", "0").strip() == "1"
_REQ_LOG_MAX = 10 * 1024 * 1024
_REQ_LOG_KEEP = 5
_BLOCK_MAX_CHARS = 600
_BLOCK_MAX_LINES = 10

# 记账（B5/B2/B4/B7 共用）：calls = 实际送模型的句数，kept = 保原文的句数
_STATS = {"calls": 0, "kept": 0, "block_keep": 0, "missing_key": 0,
          "line_bad": 0, "guard": 0, "glossary_miss": 0}
_STATS_LOCK = None
_PJ_LAST = {}
_REQ_LOG_LOCK = None


def translation_stats():
    """B5/B2：给验收脚本与界面读的记账快照。"""
    return dict(_STATS)


def _stats_add(key, n=1):
    global _STATS_LOCK
    if _STATS_LOCK is None:
        import threading
        _STATS_LOCK = threading.Lock()
    with _STATS_LOCK:
        _STATS[key] = _STATS.get(key, 0) + n


# ★ 2026-12-10：翻译统计行 @@TRSTAT@@（永远输出，默认开）。
#   total=总句数 ok=正常译出 kept=失败后保留原文 failed=失败且未保留。
#   ratio = (kept + failed) / total，即「没能正常译出」的比例（保留2位）。
_TRSTAT_EMITTED = False


def _trstat_snapshot(total, kept, failed):
    total = max(0, int(total or 0))
    kept = max(0, int(kept or 0))
    failed = max(0, int(failed or 0))
    ok = total - kept - failed
    if ok < 0:
        ok = 0
    ratio = 0.0 if total <= 0 else round((kept + failed) / float(total), 2)
    return {"total": total, "ok": ok, "kept": kept,
            "failed": failed, "ratio": ratio}


def _emit_trstat(total, kept, failed):
    """在所有既有输出之后只追加一行 `@@TRSTAT@@ {json}`。"""
    global _TRSTAT_EMITTED
    if _TRSTAT_EMITTED:
        return
    _TRSTAT_EMITTED = True
    try:
        print("@@TRSTAT@@ " + json.dumps(
            _trstat_snapshot(total, kept, failed), ensure_ascii=False,
            separators=(",", ":")),
            flush=True)
    except Exception:
        pass


def _pj(stage, cur, total, msg=""):
    """C1：额外打印一行 `@@PJ@@ {json}`；原有输出完全不动。

    同一 stage 内 cur / pct 只增不减（调用方即使重复上报也不会回退）。
    """
    if not _PROGRESS_JSON:
        return
    total = max(1, int(total))
    cur = max(0, min(int(cur), total))
    st = _PJ_LAST.setdefault(stage, {"cur": 0, "pct": -1})
    if cur < st["cur"]:
        cur = st["cur"]
    pct = int(round(cur * 100.0 / total))
    if pct < st["pct"]:
        pct = st["pct"]
    st["cur"], st["pct"] = cur, pct
    try:
        print("@@PJ@@ " + json.dumps(
            {"stage": stage, "cur": cur, "total": total,
             "pct": pct, "msg": msg}, ensure_ascii=False), flush=True)
    except Exception:
        pass


def _req_log_path():
    return _p(os.path.join("logs", "llm_requests.jsonl"))


def _rotate_req_log(path):
    """C3：10MB 轮转，最多保留 5 份旧文件（.1 最新）。"""
    try:
        if os.path.getsize(path) < _REQ_LOG_MAX:
            return
    except OSError:
        return
    for i in range(_REQ_LOG_KEEP, 0, -1):
        src_p = path if i == 1 else "%s.%d" % (path, i - 1)
        dst_p = "%s.%d" % (path, i)
        try:
            os.replace(src_p, dst_p)
        except OSError:
            pass


def _req_log(stage, t0, prompt_chars, resp, ok, err=""):
    """C3：每次 LLM 调用一行 JSON（ts/stage/model/ms/prompt_chars/resp_chars/ok）。"""
    if not _REQ_LOG:
        return
    global _REQ_LOG_LOCK
    if _REQ_LOG_LOCK is None:
        import threading
        _REQ_LOG_LOCK = threading.Lock()
    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "model": _LLM_MODEL or os.path.basename(MODEL or ""),
        "ms": int((time.time() - t0) * 1000),
        "prompt_chars": int(prompt_chars),
        "resp_chars": len(resp or ""),
        "ok": bool(ok),
    }
    if not ok and err:
        rec["err"] = err[:200]
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    try:
        with _REQ_LOG_LOCK:
            path = _req_log_path()
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            _rotate_req_log(path)
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line)
    except Exception:
        pass


def _length_guard(zh, ja):
    """B4：返回 "丢成分(0.xx)" / "灌水(x.xx)" / ""；只做判据，不改文本。"""
    n_zh = len((zh or "").strip())
    n_ja = len((ja or "").strip())
    if n_zh <= 0 or n_ja <= 0:
        return ""
    ratio = n_zh / float(n_ja)
    if ratio < _GUARD_LOW:
        return "丢成分(%.2f)" % ratio
    if ratio > _GUARD_HIGH:
        return "灌水(%.2f)" % ratio
    return ""


def _glossary_check(ja, zh, glossary):
    """B7：译后回查——有译名的术语没出现在译文里，只记录 `[术语未采用]`。"""
    if not _TR_GLOSSARY_BLOCK or not glossary:
        return
    miss = []
    for t in glossary:
        src = t.get("src") or ""
        dst = t.get("dst") or ""
        if src and dst and src in (ja or "") and dst not in (zh or ""):
            miss.append(src)
    if miss:
        _stats_add("glossary_miss", len(miss))
        print("  [术语未采用] " + "、".join(miss[:8]), flush=True)


_REFLECT_MARK = re.compile(r"(?:重写|最终译文|修正后)\s*[:：]\s*", re.S)


def _reflect_prompt():
    """B6：三段式输出要求（只有长句会拼进 system）。"""
    return ("\n请按三段式输出，每段单独一行：\n"
            "初始译文：（先给一版译文）\n"
            "问题：（初译哪里不自然 / 不忠实）\n"
            "重写：（给出最终译文，只写中文，一行）")


def _parse_reflect(raw):
    """B6：取「重写」段；模型没照做时原样返回，不硬切。"""
    s = (raw or "").strip()
    if not s:
        return s
    marks = list(_REFLECT_MARK.finditer(s))
    if not marks:
        return s
    out = s[marks[-1].end():].strip()
    if not out:
        return s
    out = out.splitlines()[0].strip()
    return out or s


def _brace_slice(s):
    """B1：坏 JSON 容错——先试首尾花括号，再试方括号。"""
    for op, cl in (("{", "}"), ("[", "]")):
        i, j = s.find(op), s.rfind(cl)
        if 0 <= i < j:
            return s[i:j + 1]
    return ""


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)

# 2026-12-10：模型偶尔漏逗号（实测 school1 出 `"1": "…""2": …` 这种）。严格解析失败时
# 按 "键": "值" 逐对抠出来兜底，避免整块 10 行都退回原文。
_PAIR = re.compile(r'"(\d{1,3})"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _extract_json(raw):
    """B1：json.loads → 首尾 {...} 截取 → 再失败返回 None。"""
    s = (raw or "").strip()
    if not s:
        return None
    s2 = _FENCE.sub("", s).strip()
    for cand in (s2, _brace_slice(s2), _brace_slice(s)):
        if not cand:
            continue
        try:
            d = json.loads(cand)
        except Exception:
            continue
        if isinstance(d, dict):
            return d
        if isinstance(d, list):
            return {str(i + 1): v for i, v in enumerate(d)}
    # 兜底：坏 JSON（漏逗号/漏括号）按键值对抠
    pairs = _PAIR.findall(s2) or _PAIR.findall(s)
    if pairs:
        d = {}
        for k, v in pairs:
            try:
                d[k] = json.loads('"' + v + '"')
            except Exception:
                d[k] = v
        if d:
            print("  [JSON容错] 坏 JSON 抠出 %d 对" % len(d), flush=True)
            return d
    return None


def _json_values(d, n):
    """B2：只认 1..n 的数字键、值必须是非空字符串；多余键直接忽略。"""
    got = {}
    for k, v in (d or {}).items():
        m = re.search(r"(\d+)", str(k))
        if not m or not isinstance(v, str):
            continue
        i = int(m.group(1))
        v = _sanitize_zh(v)
        if 1 <= i <= n and v:
            got[i] = v
    return got


def _chunks(texts, max_chars=_BLOCK_MAX_CHARS, max_lines=_BLOCK_MAX_LINES):
    """B1：块 ≤600 字符 / ≤10 行；单句超长时独占一块（不切开句子）。"""
    cur, n = [], 0
    for t in texts:
        if cur and (n + len(t) > max_chars or len(cur) >= max_lines):
            yield cur
            cur, n = [], 0
        cur.append(t)
        n += len(t)
    if cur:
        yield cur


def _block_system(n, texts, glossary, ctx, style):
    """B1/B3：块级 system（块内术语命中 + 上下文提示 + 输出格式要求）。"""
    base = SYSTEM + _builtin_prompt()
    system = cloud_system(base) if _ENDPOINT else base
    if _TR_GLOSSARY_BLOCK:
        system += _glossary_prompt(" ".join(texts), glossary)
    if ctx and _CTX_STYLE != "turns":
        ja0, zh0 = ctx[-1]
        if ja0 and zh0:
            system += ("\n上一句（仅供理解上下文，不要重复它的内容）："
                       + ja0[:60] + " → " + zh0[:60])
    if style == "json":
        system += ("\n这次给你 %d 行日文，放在一个 JSON 对象里（键是序号字符串）。"
                   "请只输出同样键的 JSON 对象，例如 "
                   "{\"1\": \"译文\", \"2\": \"译文\"}；行数必须和输入一样多，"
                   "不要合并、不要漏行、不要加解释。" % n)
    else:
        system += _batch_prompt(n)
    return system


def _block_call(port, system, body, temp, max_tokens=2400, stage="block"):
    """B1/B3：块请求统一入口（云端 chat / 本地原始模板 / 本地 chat）。"""
    if _ENDPOINT:
        return _remote_chat(system, body, temp, max_tokens=max_tokens, stage=stage)
    if LORA_PATH or _GEMMA:
        return _raw_completion(port, system, body, temp, stage=stage)
    payload = {
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": body}],
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": False,
    }
    _t0 = time.time()
    _prompt_chars = len(system) + len(body)
    _raw = ""
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        _raw = d["choices"][0]["message"]["content"]
    except Exception as e:
        _req_log(stage, _t0, _prompt_chars, "", False,
                 "%s: %s" % (type(e).__name__, e))
        raise
    _req_log(stage, _t0, _prompt_chars, _raw, True)
    return _raw


def _guard_report(out, texts, block=True):
    """B4：块级守门检查；返回命中的 [(行号, 判据)]。"""
    hits = []
    if not _TR_GUARD:
        return hits
    for i, zh in enumerate(out):
        g = _length_guard(zh, texts[i])
        if g:
            hits.append((i + 1, g))
    return hits


def _translate_block_json(port, texts, glossary, ctx=None, pre_map=None,
                          temp=0.1):
    """B1/B2：分块 JSON 契约。返回与 texts 等长的 list；不抛（除配置错误）。"""
    n = len(texts)
    if not texts:
        return []
    sends = [_ono_pre(apply_pre(t, pre_map) if pre_map else t) for t in texts]
    system = _block_system(n, sends, glossary, ctx, "json")
    body = json.dumps({str(i + 1): t for i, t in enumerate(sends)},
                      ensure_ascii=False)
    last = ""
    best = None
    guard_retried = False
    for attempt in range(3):
        try:
            raw = _block_call(port, system, body, temp,
                              max_tokens=min(6000, 200 + 200 * n),
                              stage="block-json")
        except Exception as e:
            if isinstance(e, RuntimeError) and "API Key" in str(e):
                raise
            last = "%s: %s" % (type(e).__name__, e)
            continue
        d = _extract_json(raw)
        if d is None:
            last = "JSON 解析失败"
            print("  [JSON坏] 第 %d 次：%s"
                  % (attempt + 1, (raw or "")[:60].replace("\n", " ")), flush=True)
            continue
        got = _json_values(d, n)
        if len(got) != n:
            best = got or best
            last = "键数量不符(%d/%d)" % (len(got), n)
            print("  [键集合] 第 %d 次：%s，整块重试"
                  % (attempt + 1, last), flush=True)
            continue
        out = [_collapse_repeats(got[i + 1]) for i in range(n)]
        hits = _guard_report(out, texts)
        if hits and not guard_retried:
            guard_retried = True
            _stats_add("guard")
            print("  [守门] " + "；".join("第%d行%s" % h for h in hits[:5])
                  + "，整块重试一次", flush=True)
            continue
        for _i, _g in hits:
            _stats_add("guard")
            print("  [守门] 第 %d 行%s（只记录）" % (_i, _g), flush=True)
        _glossary_check(" ".join(texts), " ".join(out), glossary)
        return out
    if best:
        out = []
        for i, t in enumerate(texts, 1):
            if i in best:
                out.append(_collapse_repeats(best[i]))
            else:
                _stats_add("missing_key")
                print("  [缺键] 第 %d 行用原文回填" % i, flush=True)
                out.append(t)
        return out
    _stats_add("block_keep", n)
    print("  [整块保原文] %d 行（3 次坏 JSON：%s）" % (n, last), flush=True)
    return list(texts)


def _translate_block_text(port, texts, glossary, ctx=None, pre_map=None,
                          temp=0.1):
    """B3：纯文本编号行契约——行数不符重试 3 次，最终失败整块保原文。"""
    n = len(texts)
    if not texts:
        return []
    sends = [_ono_pre(apply_pre(t, pre_map) if pre_map else t) for t in texts]
    system = _block_system(n, sends, glossary, ctx, "lines")
    body = "<start>\n" + "\n".join(
        "[%d] %s" % (i + 1, t) for i, t in enumerate(sends)) + "\n<end>"
    last = ""
    best = None
    guard_retried = False
    for attempt in range(3):
        try:
            raw = _block_call(port, system, body, temp,
                              max_tokens=min(6000, 160 + 140 * n),
                              stage="block-text")
        except Exception as e:
            if isinstance(e, RuntimeError) and "API Key" in str(e):
                raise
            last = "%s: %s" % (type(e).__name__, e)
            continue
        got = {}
        for ln in (raw or "").splitlines():
            m = re.match(r"\s*\[?(\d{1,3})\]?[.、:：]?\s*(.*)$", ln)
            if not m:
                continue
            k = int(m.group(1))
            v = _sanitize_zh(m.group(2).strip())
            if 1 <= k <= n and v:
                got[k] = v
        if len(got) != n:
            best = got or best
            last = "行数不符(%d/%d)" % (len(got), n)
            print("  [行数不符] 第 %d 次：%s，整块重试"
                  % (attempt + 1, last), flush=True)
            continue
        out = [_collapse_repeats(got[i + 1]) for i in range(n)]
        hits = _guard_report(out, texts)
        if hits and not guard_retried:
            guard_retried = True
            _stats_add("guard")
            print("  [守门] " + "；".join("第%d行%s" % h for h in hits[:5])
                  + "，整块重试一次", flush=True)
            continue
        for _i, _g in hits:
            _stats_add("guard")
            print("  [守门] 第 %d 行%s（只记录）" % (_i, _g), flush=True)
        _glossary_check(" ".join(texts), " ".join(out), glossary)
        return out
    if best:
        out = []
        for i, t in enumerate(texts, 1):
            if i in best:
                out.append(_collapse_repeats(best[i]))
            else:
                _stats_add("line_bad")
                print("  [行数不符] 第 %d 行用原文回填" % i, flush=True)
                out.append(t)
        return out
    _stats_add("block_keep", n)
    print("  [整块保原文] %d 行（行数校验 3 次失败：%s）" % (n, last), flush=True)
    return list(texts)


def _translate_blocks(port, rows, glossary, fixes, base=0, total=0):
    """B1/B3：把整份文件按块翻完，返回 {原文: 译文}（重复句只翻一次）。"""
    texts, weights = [], {}
    for r in rows:
        t = (r.get("text") or "").strip()
        if not t:
            continue
        if t not in weights:
            texts.append(t)
            weights[t] = 0
        weights[t] += 1
    if not texts:
        return {}
    out = {}
    done = 0
    ctx = []
    blocks = list(_chunks(texts))
    print("  [分块] %d 句 → %d 块（%s，每块 ≤%d 字符 / ≤%d 行）"
          % (len(texts), len(blocks),
             "JSON 契约" if _TR_JSON else "纯文本行数校验",
             _BLOCK_MAX_CHARS, _BLOCK_MAX_LINES), flush=True)
    for bi, chunk in enumerate(blocks, 1):
        fn = _translate_block_json if _TR_JSON else _translate_block_text
        try:
            res = fn(port, chunk, glossary, ctx, fixes)
        except Exception as e:
            if isinstance(e, RuntimeError) and "API Key" in str(e):
                raise
            print("  [分块失败] 第 %d 块保原文：%s: %s"
                  % (bi, type(e).__name__, e), flush=True)
            res = list(chunk)
        for t, zh in zip(chunk, res):
            if zh:
                out[t] = zh
        if res and res[-1] and res[-1] != chunk[-1]:
            ctx = [(chunk[-1], _one_line(res[-1]))]
        done += sum(weights.get(t, 1) for t in chunk)
        _pj("translate", base + done, total or done,
            "分块 %d/%d" % (bi, len(blocks)))
    return out


def fmt_time(t):
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# 双重兜底：旧版 light_asr 生成的 JSON 里可能已有 SenseVoice 事件/情绪
# emoji；模型也可能原样照抄。最终 `.chs.srt` / `.jpn.srt` 一律不保留。
_SENSEVOICE_MARKS = str.maketrans("", "", "🎼👏😀😭🤧😷😊😔😡😰🤢😮❓")


def _keep_marks(jp, zh):
    """按原文补回译文丢掉的情绪符号（…♡♪♥）。

    为什么需要（v1.30.6 实测，145,423 条 ASMR 语料统计）：
      · 76.8% 的参考译文含省略号「…」（111,661 次），是 ASMR 最主要的停顿标记
      · 句尾最高频的不是「吧/了」，而是「♡」（13,310 次，超过「吧」12,408）
      · 但模型**完全学不会**这两个符号：120 条 val 上参考含 ♡ 14%、♪ 11%，
        模型输出 0~1%；省略号靠 prompt 硬要求能到 20%，但参考只 11% —— 加多了。
    所以不让模型学，改成后处理按原文补：原文有几个就补几个，不新增。

    规则：
      · 「…」按原文计数补到句尾（原文 2 个、译文 1 个，补 1 个）
      · 「♡」「♪」「♥」原文有、译文没有 → 补到句尾
      · 只在句尾补，不往句子中间插（避免破坏语序）
    """
    if not jp or not zh:
        return zh

    # ── 省略号：原文计数（兼容「…」「...」「‥」）──────────────
    n_jp = jp.count("…") + jp.count("...") + jp.count("•••")
    if n_jp <= 0 and ("‥" in jp or "・・" in jp):
        n_jp = jp.count("‥") + jp.count("・・")
    n_zh = zh.count("…")
    if n_jp > n_zh:
        # 去掉句尾已有的标点再补（「好的。」+「…」→「好的…」）
        base = zh.rstrip()
        while base and base[-1] in "。．.!！?？、,，":
            base = base[:-1]
        zh = base + "…" * (n_jp - n_zh)

    # ── 爱心/音符：原文有、译文没有才补（不重复）────────────
    tail = zh.rstrip()
    for ch in ("♡", "♥", "♪"):
        if ch in jp and ch not in zh:
            # 句尾是句号之类就先剥掉
            while tail and tail[-1] in "。．.!！?？、,，":
                tail = tail[:-1]
            tail = tail + ch
    return tail if tail != zh.rstrip() else zh


def _one_line(s):
    """清掉非台词标记并压成单行。

    SRT 一条字幕里除了我们故意加的那一个换行，不能再有换行，否则字幕块
    会被切断（模型偶尔会吐多行、日文里也可能带换行）。
    """
    return " ".join(str(s).translate(_SENSEVOICE_MARKS).split())


def _phrase_split_on():
    """★ P0：字幕短语级切分开关（环境变量 ASMR_PHRASE_SPLIT，默认 0 关）。

    默认关闭时 tidy_rows 完全走旧行为；只有显式开 =1 时才启用「短行保护」，
    避免短语级切分产生的短行被末尾的 max(b, a+1.0) 顶到越过下一行起点。
    每次调用都读环境变量，方便单测（导入后改环境也能生效）。
    """
    return os.environ.get("ASMR_PHRASE_SPLIT", "1").strip() == "1"


def tidy_rows(rows):
    """时长上限 + 不压到下一句 + 最少 0.4 秒（与 e_字幕整理.py 一致）。"""
    out = []
    for i, r in enumerate(rows):
        a = float(r["start"])
        b = float(r["end"])
        # 行内双语是按两行的字数撑时长（日文那一行也要读完）
        n = len(r.get("zh", ""))
        if JPN_INLINE:
            n = max(n, len(r.get("jp", "")))
        # ★ v1.28.3：原来 0.9n+0.8 —— 数的是【中文字数】，而语音长度由日文
        #   音节决定，中文普遍更短 → 字幕收得太早（「话还没说完就消失」）。
        #   放宽到 1.8n+3.5，并且上下文已有「不压到下一句」的兜底。
        cap = a + max(2.5, 1.8 * n + 3.5)
        b = min(b, cap)
        # ★ v1.28.4：不再无条件压到下一句开始。只要离得开，就保底显示
        #   1.2 秒（人眼读完一行中文至少要这么久），不够才压。
        if i + 1 < len(rows):
            nxt = float(rows[i + 1]["start"])
            if nxt > a:
                b = min(b, nxt)
                b = max(b, min(a + 1.2, nxt))
        b = max(b, a + 1.0)
        # ★ P0（字幕短语级切分）：短语模式下行很短，若下一行起点离得近，
        #   上面的 max(b, a+1.0) 会把本行结束时间顶到越过下一行 start，
        #   造成两行重叠（播放器里下一行被本行吞掉）。这里把上限压到
        #   下一行起点，保证 b = min(a+显示需求, 下一行.start)。
        #   仅当 ASMR_PHRASE_SPLIT 开启时生效，默认行为完全不变。
        if _phrase_split_on() and i + 1 < len(rows):
            nxt = float(rows[i + 1]["start"])
            if nxt > a:
                b = min(b, nxt)
        out.append({**r, "start": a, "end": b})
    return out


# ── 测速结论与界面的握手 ────────────────────────────────────────────
#
# 界面弹窗问「要不要换成纯 CPU」时，脚本必须**真的停下来等** ——
# 否则弹窗还没等人点，翻译已经用核显跑起来了，用户的选择等于没用。
# 握手方式：界面把结论写进 {数据目录}\_bench_choice.txt（cpu / vulkan），
# 脚本每 200ms 看一次文件；超时就自己选更快的那个。
BENCH_CHOICE_FILE = "_bench_choice.txt"
# 等待秒数必须**长于**界面的倒计时（main.rs 的 BENCH_WAIT_SEC = 15 秒）。
# 两边一样长时实测会打平：脚本先判超时，界面还没把结论写下来，
# 用户点什么都来不及生效。留 7 秒余量给「界面决定 → 脚本读取」这段链路。
BENCH_WAIT_DEFAULT = 22.0


def _bench_choice_path():
    return os.path.join(os.getcwd(), BENCH_CHOICE_FILE)


def _read_bench_wait():
    """等待用户决定的秒数（默认 20，环境变量 ASMR_BENCH_WAIT 可改）。"""
    try:
        v = float((os.environ.get("ASMR_BENCH_WAIT", "") or "22").strip())
    except ValueError:
        v = BENCH_WAIT_DEFAULT
    return max(0.0, min(180.0, v))


def _reset_bench_choice():
    """开新一轮测速前清掉上一轮的结论文件（必须在 emit 之前调）。"""
    try:
        os.remove(_bench_choice_path())
    except OSError:
        pass


def _await_bench_choice(wait_sec):
    """等界面把用户的选择写进 _bench_choice.txt。

    返回 "cpu" / "vulkan" / ""（超时或没等）。等待期间每 5 秒在日志里
    提示还剩多久，让用户知道软件在等他而不是卡死了。
    """
    path = _bench_choice_path()
    if wait_sec <= 0:
        return ""
    t0 = time.time()
    _next_note = 5.0
    while True:
        elapsed = time.time() - t0
        if elapsed >= wait_sec:
            return ""
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                v = (f.read() or "").strip().lower()
        except OSError:
            v = ""
        if v.split(":")[0] in ("cpu", "vulkan"):
            return v          # 形如 cpu / cpu:auto（超时兜底）/ vulkan
        if elapsed >= _next_note:
            print("[测速] 等待你的选择…还剩 %d 秒（不选就自动用更快的那个）"
                  % int(wait_sec - elapsed), flush=True)
            _next_note += 5.0
        time.sleep(0.2)


def _pf_start(rows, glossary, fixes, port):
    """云端模式：按块并发翻译的调度器。

    ★ 为什么分块而不是一次性全发：单句翻译看不到上一句，被动/主动语态和
      代词指代会漂 —— 实测 30 段 ASMR 台词里有 1 条把「被偷吃」翻成
      「想偷吃」。块内（_LLM_WORKERS 句）共享「上一块末尾的译文」当上下文，
      块与块按主循环的消费顺序推进，块边界天然对齐，不用额外同步。
    ★ 同一句原文只翻一次：ASMR 里「気持ちいい」这类重复极多，命中缓存
      直接返回，连请求都不再发。
    """
    if _LLM_WORKERS <= 1 or not _ENDPOINT:
        return None
    from concurrent.futures import ThreadPoolExecutor
    uniq, seen = [], set()
    for r in rows:
        t = (r.get("text") or "").strip()
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    if not uniq:
        return None
    print("[云端] 批量翻译：%d 句 / 每批 %d 句 / 双批并发"
          % (len(uniq), _LLM_WORKERS), flush=True)
    return {
        "pool": ThreadPoolExecutor(max_workers=2),
        "list": uniq, "pos": 0, "blks": [], "cache": {},
        "port": port, "glossary": glossary, "fixes": fixes,
    }


def _submit_block(pf, ctx):
    """把下一批（_LLM_WORKERS 句）作为一个请求提交，返回块描述。"""
    chunk = pf["list"][pf["pos"]:pf["pos"] + _LLM_WORKERS]
    if not chunk:
        return None
    todo = [t for t in chunk if t not in pf["cache"]]
    fut = (pf["pool"].submit(_translate_batch, todo, pf["glossary"], list(ctx or []))
           if todo else None)
    pf["pos"] += len(chunk)
    return {"order": todo, "fut": fut}


def _harvest(pf, blk, ctx):
    """等这一块落地，把译文写进缓存；批量失败就逐句补。"""
    res = None
    if blk["fut"] is not None:
        try:
            res = blk["fut"].result()
        except Exception:
            res = None
    if res:
        for t, zh in zip(blk["order"], res):
            if zh:
                pf["cache"][t] = zh
    for t in blk["order"]:
        if t in pf["cache"]:
            continue
        # 整块解析不齐或请求失败 → 这一句单独翻（保证不漏）
        try:
            zh = translate(pf["port"], t, pf["glossary"], 0.0,
                           list(ctx or []), pf["fixes"])
            if zh:
                pf["cache"][t] = zh
        except Exception:
            pass
    blk["fut"] = None


def _pf_take(pf, text, ctx):
    """取一句译文；内部按批推进，队列里始终留两块在飞。"""
    if pf is None:
        return None
    if text in pf["cache"]:
        return pf["cache"][text]
    blks = pf["blks"]
    while len(blks) < 2:
        b = _submit_block(pf, ctx)
        if b is None:
            break
        blks.append(b)
    for b in list(blks):
        if text in b["order"]:
            _harvest(pf, b, ctx)
            if b in blks:
                blks.remove(b)
            break
    return pf["cache"].get(text)


def main():
    # ★ 只取第2步（light_asr.py）产出的 <名>.json。
    #   同一个文件如果先跑过全量模式，2vad\ 里还会留着 pyannote 的
    #   <名>.vad.json —— 它的结构是 {"segments": [[a,b],...]}，
    #   不是 [{start,end,text}]。原来一起 glob 进来后会先遍历到字典的
    #   键名 'segments'，然后 r.get("text") 抛
    #   AttributeError: 'str' object has no attribute 'get'。
    files = [f for f in sorted(glob.glob(os.path.join(VAD_DIR, "*.json")))
             if not f.endswith(".vad.json")]
    if not files:
        print(f"在 {VAD_DIR} 中没有找到转写结果（先跑第2步）")
        sys.exit(1)
    # ★ v1.40.9：云端模式不需要本地 llama-server 和 1.8B 模型，
    #   所以这个检查只在「走本地」时才做 —— 否则精简安装的机器
    #   即使只是想用云端 API 也会被挡住。
    if not _ENDPOINT:
        if not os.path.isfile(LLAMA) or not os.path.isfile(MODEL):
            print(f"[失败] 缺少兼容模式组件：{LLAMA} 或 {MODEL}")
            sys.exit(1)
        print(f"[模型] 兼容模式翻译用：{os.path.basename(MODEL)}")

    port = free_port()

    # ★ C1（P0/P1）：先数出全文件总段数，@@PJ@@ 的 pct 才能只增不减
    _seg_total = 0
    for _fp in files:
        try:
            with open(_fp, encoding="utf-8") as _fh:
                _seg_total += sum(1 for _r in json.load(_fh)
                                  if (_r.get("text") or "").strip())
        except Exception:
            pass
    _seg_done = 0
    _pj("translate", 0, _seg_total, "开始")

    def start_server(device, use_lora):
        cmd = [LLAMA, "--model", MODEL, "--host", "127.0.0.1", "--port", str(port),
               "--device", device, "-c", "4096", "-np", "1", "--no-webui",
               # ★ v1.30.3：开 /metrics，界面靠它显示实时 tok/s。
               #   安卓版就是这么做的（--metrics + Prometheus 文本解析），
               #   用户能立刻看出「模型是不是在干活」，而不是盯着进度条猜。
               "--metrics",
               # ★ v1.30.6：反重复从 repeat-penalty 换成 DRY（实测 repeat-penalty 无效）。
               #
               #   依据（2026-11-23 在评测机上用同一模型、6 条退化用例实测）：
               #     repeat-penalty 1.1  短句×12 → 214 字（反而更长）、长原文×20 → 240 字（没动）
               #     DRY 0.8              同 6 条全部压到 16~35 字，正常句输出一字未变
               #   原因：repeat-penalty 惩罚「token 出现过」，模型刷屏时在变花样
               #   （停下 → 停下吧 → 停下呀），每次都是新组合，抓不住；
               #   DRY 惩罚 n-gram 序列，检测到「停下，停下」这种重复才压。
               #   质量影响（120 条 val 实测）：f1 完全相同，sim 差 0.0015（噪声级）。
               #   allowed-length 2：允许「嘿嘿」「嗯嗯」这种两字内的正常重复。
               "--dry-multiplier", "0.8",
               "--dry-base", "1.75",
               "--dry-allowed-length", "2",
               "--dry-penalty-last-n", "64",
               "--log-verbosity", "0"]
        if use_lora and LORA_PATH:
            # 加载失败宁可起不来走下面的 CPU 回退，也不静默丢增强
            cmd += ["--lora", LORA_PATH]
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=".",
            # CREATE_NO_WINDOW：否则翻译时会在屏幕上闪一个黑框
            creationflags=0x08000000,
        )

    dev, dev_name = ("none", "CPU") if _ENDPOINT else pick_device()

    # ★ v1.30.3：开跑前测速（纯 CPU vs Vulkan），选更快的那个。
    #
    #   起因（用户实测指出「感觉比之前慢」）：1.8B 这种小模型在核显上
    #   反而更慢 —— 每算一段都要把模型从内存搬过去，搬运开销超过核显
    #   省下的时间。实测本机（Ryzen 7 7700 + Radeon 核显）：
    #     纯 CPU  1388 ms/句
    #     核显    2752 ms/句   ← 慢 2 倍
    #   用内置的三句日常日语做基准（不读用户素材），6~15 秒完成，
    #   相对整批任务可忽略，但可能省掉一半以上时间。
    #
    #   ASMR_NO_BENCH=1 可跳过测速（调试/不想等的时候用）。
    # ★ 2026-12-09：多设备测速（用户拍板的设计）
    #
    #   以前只比「纯 CPU vs Vulkan1」，而 VulkanN 的编号跟性能、跟显卡类型
    #   都没有关系（本机实测 Vulkan0 才是 RTX 5070，Vulkan1 是 AMD 核显），
    #   等于永远只测核显、N 卡一次都测不到。
    #
    #   现在：列出全部 Vulkan 设备 + 当前选择 + 纯 CPU，逐个测速，
    #   发现明显更快的就 emit("bench2") 让界面提醒用户，由用户决定切不切。
    #   结果按「设备名 + 模型文件大小」缓存 7 天，免得每次启动都等它测完。
    if not _ENDPOINT and os.environ.get("ASMR_NO_BENCH", "").strip() != "1":
        try:
            import bench_device as _bd

            _devs = _bd.list_vulkan_devices(LLAMA)
            _cands = []
            _seen = set()

            def _add(dv, nm):
                dv = str(dv)
                if dv in _seen:
                    return
                _seen.add(dv)
                _cands.append({"dev": dv, "name": nm})

            # 当前选择优先（用户手选的或自动策略选的）
            if dev != "none":
                _add(dev, dev_name)
            # 纯 CPU 始终参与，它是「其它都不行」的兜底
            _add("none", "纯 CPU")
            # 其余全部 Vulkan 设备（空闲显存 < 2 GB 的跳过：装不下 3.4 GB 模型）
            for _d in _devs:
                if int(_d.get("free_mib") or 0) < 2000:
                    continue
                _add(_d["dev"], _d["name"])

            _cache_p = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "_bench_cache.json")
            _key = "|".join(["%s=%s" % (c["dev"], c["name"]) for c in _cands])
            _rows = None
            _cached = None
            try:
                with open(_cache_p, encoding="utf-8") as _fh:
                    _cached = json.load(_fh)
            except Exception:
                _cached = None
            if (isinstance(_cached, dict) and _cached.get("key") == _key
                    and isinstance(_cached.get("rows"), list)
                    and _cached.get("ts", 0) > time.time() - 7 * 86400
                    and len(_cached["rows"]) == len(_cands)):
                _rows = _cached["rows"]
                print("[测速] 复用上次结果（7 天内有效）：" + " / ".join(
                    "%s %.0fms" % (r["name"], r["ms"]) for r in _rows
                    if r.get("ms")), flush=True)
            if _rows is None:
                if len(_cands) > 1:
                    print("[测速] 正在比较 %d 个设备的速度（只做一次，约 1 分钟）…"
                          % len(_cands), flush=True)
                _rows = _bd.bench_all(LLAMA, MODEL, LORA_PATH, _cands,
                                      samples=_bd._pick_samples()[:2])
                try:
                    with open(_cache_p, "w", encoding="utf-8") as _fh:
                        json.dump({"key": _key, "ts": time.time(), "rows": _rows},
                                  _fh, ensure_ascii=False)
                except Exception:
                    pass

            _ok = [r for r in _rows if r.get("ms")]
            if _ok:
                print("[测速] " + " / ".join(
                    "%s %.0fms/句" % (r["name"], r["ms"]) for r in _ok),
                    flush=True)
                _best = _ok[0]
                _cur = next((r for r in _ok if r["dev"] == dev), None)
                _cur_ms = _cur["ms"] if _cur else None
                # 只在「别的设备比当前快 15% 以上」时才打扰用户
                if (_best["dev"] != dev and _cur_ms
                        and _best["ms"] < _cur_ms * 0.85):
                    _reset_bench_choice()
                    _advice = (
                        "测速结果：%s 约 %.0f ms/句，%s 约 %.0f ms/句，"
                        "这次测下来 %s 更快"
                        % (dev_name, _cur_ms, _best["name"], _best["ms"],
                           _best["name"]))
                    # 协议沿用 bench：prefer 只能是 cpu / vulkan，
                    # 具体切到哪个 Vulkan 设备由这里的 _best 记住。
                    emit("bench",
                         "cpu" if _best["dev"] == "none" else "vulkan",
                         "%.0f" % _cur_ms, "%.0f" % _best["ms"],
                         "1", _advice)
                    print("[测速] " + _advice, flush=True)
                    _wait = _read_bench_wait()
                    if _wait > 0:
                        print("[测速] 等界面上的选择（最多 %d 秒）…"
                              % int(_wait), flush=True)
                    _choice = _await_bench_choice(_wait)
                    _picked = _choice.split(":")[0]
                    if _picked == "cpu":
                        dev, dev_name = "none", "CPU"
                        print("[测速] 已按你的选择改用纯 CPU", flush=True)
                    elif _picked == "vulkan":
                        dev, dev_name = _best["dev"], _best["name"]
                        print("[测速] 已按你的选择切换到 %s" % dev_name,
                              flush=True)
                    else:
                        print("[测速] 没有收到选择，保持 %s" % dev_name,
                              flush=True)
                else:
                    print("[测速] 当前设备已是最快（或差距不到 15%），不打扰",
                          flush=True)
        except Exception as _e:
            print(f"[测速] 跳过（{type(_e).__name__}: {_e}）", flush=True)

    use_lora = bool(LORA_PATH)
    # ★ v1.40.9：云端模式没有本地模型、也没有 LoRA，这两行提示跳过，
    #   免得日志里出现「翻译增强适配器：启用（CPU）」这种和事实不符的话。
    if _ENDPOINT:
        print("[设备] 识别使用：CPU（Haas-ja）；翻译走云端", flush=True)
    else:
        if LORA_PATH:
            print(f"[LoRA] 翻译增强适配器：{'启用（' + dev_name + '）' if use_lora else '本次不启用（ASMR_TRANSLATE_LORA=off）'}",
                  flush=True)
        print(f"[设备] 翻译使用：{dev_name}（{dev}）", flush=True)
    # ★ v1.40.9：云端模式下本地模型不常驻，等真失败再拉起来。
    _P = [None]

    def _boot_local(_dev, _lora):
        p = start_server(_dev, _lora)
        if wait_health(port, proc=p):
            return p
        # 选中设备加载失败（显存不够 / OOM / 驱动问题）→ 回退 CPU 重试一次。
        # 千问评审指出：--list-devices 的 free 是瞬时值，不能保证加载时还够。
        print("[回退] 该设备加载失败，改用 CPU 重试", flush=True)
        try:
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        # ★ v1.30.4：CPU 也挂 LoRA。2026-11-18 实测（llama-server
        #   --device none + 手写 hy 模板 + cache_prompt）：挂与不挂
        #   都是 ~24 tok/s，每句 0.24~0.68 s，没有额外代价。
        p2 = start_server("none", bool(LORA_PATH))
        if not wait_health(port, proc=p2):
            print("[失败] llama-server 启动超时")
            sys.exit(1)
        return p2

    global _ENSURE_LOCAL

    def _ensure_local():
        if _P[0] is None:
            _P[0] = _boot_local("none", bool(LORA_PATH))

    if _ENDPOINT:
        if not _LLM_MODEL:
            print("[失败] 云端模式必须填模型名（如 deepseek-chat）")
            sys.exit(1)
        print(f"[云端] 翻译走外部端点：{_chat_url()}（模型 {_LLM_MODEL}）",
              flush=True)
        print("[云端] 本地 1.8B 模型本次不启动；云端连续失败会自动拉起",
              flush=True)
        _ENSURE_LOCAL = _ensure_local
    else:
        print(f"启动内置 llama.cpp（端口 {port}）...", flush=True)
        _P[0] = _boot_local(dev, use_lora)
        print("llama-server 就绪", flush=True)
    # ★ 2026-12-10：逐句统计（TRSTAT 用）。
    _trc = {"kept": 0, "drop": 0}
    try:

        # ★ v1.30.3：状态采集器（模型吞吐 / GPU 或 CPU 指标）。
        #   必须传【实际推理设备】—— 跑在独显上就显示显卡 SM 频率，
        #   跑在核显上显示核显利用率，纯 CPU 才显示 CPU 频率。
        #   一律显示 CPU 频率是错的：CPU 5.3GHz 满频但核显在慢慢算，
        #   用户会被误导。
        _probe = None
        if _P[0] is not None and StatusProbe is not None:
            try:
                _lpid = find_llama_pid() if find_llama_pid else None
                _probe = StatusProbe(port, dev, _lpid)
                print(f"[状态] 采集已启用（设备={dev} llama pid={_lpid}）",
                      flush=True)
            except Exception as _e:
                print(f"[状态] 采集不可用（{type(_e).__name__}）", flush=True)
        print(
            "[字幕] 日文字幕："
            + (
                "单独成文件（额外写一份 <名字>.jpn.srt）"
                if JPN_SEPARATE
                else "并进中文（每条字幕两行：日文在上、中文在下）"
                if JPN_SUB
                else "关闭（只写中文）"
            ),
            flush=True,
        )

        os.makedirs(ASR_DIR, exist_ok=True)
        total = len(files)
        ok = 0
        total_failed = 0
        t_start = time.time()
        for idx, fp in enumerate(files, 1):
            stem = os.path.splitext(os.path.basename(fp))[0]
            rows = json.load(open(fp, encoding="utf-8"))
            glossary = load_glossary(stem)
            # ★ v1.30.4：错译 → 标准译 的替换表（可缺省，缺省时什么都不改）
            fixes = load_fixes(stem)
            print(f"\n翻译: {os.path.basename(fp)}（{len(rows)} 段）", flush=True)

            done = []
            failed = []
            _c0, _k0 = _STATS["calls"], _STATS["kept"]
            # ★ v1.30.3：段进度（与 light_asr 同口径，借鉴安卓版设计）。
            #   翻译是最慢的一步（每段约 1~2 秒 × 几百段），界面只有
            #   「第3步」时用户完全不知道还要多久。这里每 20 段打点：
            #   已译/总数 + 每分钟几段 + 预计剩余。
            # ★ B1/B3（P0/P1）：分块契约开启时先把整份文件按块翻完，
            #   逐句循环只取结果；此时不再走云端预取，避免同一句翻两遍。
            _use_blocks = bool(_TR_JSON or _TR_LINE_CHECK)
            _pre = (_translate_blocks(port, rows, glossary, fixes,
                                      base=_seg_done, total=_seg_total)
                    if _use_blocks else {})
            _pf = None if _use_blocks else _pf_start(rows, glossary, fixes, port)
            _n_all = len([1 for r in rows if (r.get("text") or "").strip()])
            _t_tr0 = time.time()
            _n_done = 0
            _prev_zh, _prev_src = "", ""
            # ★ v1.30.6：上下文窗口（前 N 句的 ja/zh 对）
            _ctx = []
            for r in rows:
                text = (r.get("text") or "").strip()
                if not text:
                    continue
                # ★ v1.28.5：失败绝不写日文原文，也绝不静默丢条。
                #   内部已重试 3 次；这一层再收集起来整批复试一次。
                #   仍然失败的会在末尾明确列出并让本步退出码非 0，
                #   用户能一眼看出「这次不全」，而不是拿到一份混着日文的字幕。
                try:
                    # ★ B1/B3：分块结果优先（缺键/整块失败时块内已回填原文）
                    zh = _pre.get(text) if _pre else None
                    if zh is None:
                        zh = _pf_take(_pf, text, _ctx)
                    if zh is None:
                        zh = translate(port, text, glossary, ctx=_ctx,
                                       pre_map=fixes)
                except Exception as e:
                    _trc["drop"] += 1
                    failed.append({"start": r["start"], "end": r["end"], "jp": text, "err": str(e)})
                    print(f"  [失败] {type(e).__name__}: {e}", flush=True)
                    continue
                # ★ v1.30.4：与上一句一字不差、但日文原文不同 → 多半是
                #   循环退化的产物。换更高温度重译一次；仍然相同就保留
                #   （有些段落原文确实该译成同一句）。
                if len(zh) >= 10 and zh == _prev_zh and text != _prev_src:
                    try:
                        zh2 = translate(port, text, glossary, bump=0.6, ctx=_ctx, pre_map=fixes)
                        if zh2 and zh2 != _prev_zh:
                            print(f"  [去重] 与上一句相同，换温度重译 → {zh2[:30]}", flush=True)
                            zh = zh2
                    except Exception:
                        pass
                if zh is not None and zh.strip() == text.strip():
                    _trc["kept"] += 1
                done.append({"start": r["start"], "end": r["end"],
                             "zh": _keep_marks(text, zh), "jp": text})
                _seg_done += 1
                _prev_zh, _prev_src = zh, text
                if _CTX_N > 0:
                    _ctx.append((text, zh))
                    if len(_ctx) > _CTX_N:
                        _ctx.pop(0)
                print(f"[{float(r['start']):.2f}s -> {float(r['end']):.2f}s]: {zh}", flush=True)
                # ★ 段进度：每 20 段或最后一段
                _n_done += 1
                if _n_done % 20 == 0 or _n_done == _n_all:
                    _el = time.time() - _t_tr0
                    _spm = _n_done / max(0.01, _el) * 60.0
                    _left = (_n_all - _n_done) / max(0.001, _spm) if _spm > 0 else 0
                    # ★ 状态采集：模型 tok/s + CPU 占用 + 实时频率。
                    #   与段进度同频（每 20 段），避免日志刷屏。
                    _st = _probe.poll() if _probe else ""
                    print(f"    翻译 {_n_done}/{_n_all} 段"
                          f"（{_n_done / max(1, _n_all) * 100:.0f}%）"
                          f"  {_spm:.1f} 段/分  剩约 {_left:.0f} 分"
                          + (f"  · {_st}" if _st else ""), flush=True)
                    emit("segs", _n_done, _n_all, round(_spm, 2), int(_left))
                    # ★ C1（P0/P1）：结构化进度行（只加输出，不改解析）
                    _pj("translate", _seg_done, _seg_total,
                        "%d/%d 段" % (_seg_done, _seg_total))
                    if _st:
                        emit("stat", _st)

            if _pf is not None:
                # 预取已完成，别再让线程池挂着（未消费的 Future 直接丢）
                try:
                    _pf["pool"].shutdown(wait=False)
                except Exception:
                    pass
                _pf = None
            # 整批复试：刚才多半是 llama-server 瞬时卡住，歇 2 秒再来一轮。
            if failed:
                print(f"  [重试] {len(failed)} 句失败，2 秒后整批复试…", flush=True)
                time.sleep(2.0)
                still = []
                for it in failed:
                    try:
                        zh = translate(port, it["jp"], glossary)
                        _trc["drop"] -= 1
                        if zh is not None and zh.strip() == it["jp"].strip():
                            _trc["kept"] += 1
                        done.append({"start": it["start"], "end": it["end"], "zh": zh, "jp": it["jp"]})
                        print(f"[{float(it['start']):.2f}s 重试成功]: {zh}", flush=True)
                    except Exception as e:
                        still.append((it, str(e)))
                failed = still
                done.sort(key=lambda x: float(x["start"]))
            total_failed += len(failed)
            if failed:
                print(f"  [未翻译] {len(failed)} 句（本文件字幕不完整）：", flush=True)
                for it, e in failed[:10]:
                    print(f"    - {it['jp'][:40]}  ({e})", flush=True)

            # ★ B5（P0/P1）：整文件失败率 >50% 才 raise；≥3 句才判，
            #   避免「1 句必失败」的测试被误当成整批失败。
            _calls_f = _STATS["calls"] - _c0
            _kept_f = _STATS["kept"] - _k0
            if (_TR_KEEP_FAILED and _calls_f >= _FAIL_RATE_MIN_CALLS
                    and _kept_f / float(_calls_f) > _FAIL_RATE_RAISE):
                print("  [失败] 本文件 %.0f%% 的句子保了原文（%d/%d），"
                      "失败率 >50%%" % (_kept_f * 100.0 / _calls_f,
                                        _kept_f, _calls_f), flush=True)
                raise RuntimeError(
                    "翻译失败率 %.0f%% > 50%%（%d/%d 句保原文）"
                    % (_kept_f * 100.0 / _calls_f, _kept_f, _calls_f))

            tidy = tidy_rows(done)
            lines = []
            for i, r in enumerate(tidy, 1):
                zh = _one_line(r["zh"])
                # ★ v1.30.4：术语后处理放在最后一步（压缩/去重之后），
                #   替换表里的写法是「用户看到的标准写法」，不该被前面的
                #   去重逻辑再动一遍。
                zh = apply_fixes(zh, fixes)
                if JPN_INLINE:
                    # 一条字幕两行：日文原文在上、中文在下。两条都用 \n 分隔，
                    # 中间不能再有空行（空行会切断 SRT 块）。
                    jp = _one_line(r.get("jp", ""))
                    body = f"{jp}\n{zh}" if jp else zh
                else:
                    body = zh
                lines.append(
                    f"{i}\n{fmt_time(r['start'])} --> {fmt_time(r['end'])}\n{body}\n"
                )
            out = os.path.join(ASR_DIR, stem + ".srt")
            with open(out, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            print(f"  写入 {len(lines)} 条 -> {out}", flush=True)

            if JPN_SUB and JPN_SEPARATE:
                # 额外一份纯日文，时间轴与中文完全一致。
                #   文件名必须带 `.jpn` 语言代码，播放器才会当成「另一种语言的字幕」
                #   自动加载；写成 `<名字>.jp.srt` 播放器认不出（`.jp` 是国家码，
                #   不是语言码），写成 `<名字>.srt` 又会和某种播放器的默认字幕抢位置。
                jp_lines = []
                for r in tidy:
                    jp = _one_line(r.get("jp", ""))
                    if not jp:
                        continue          # 没识别出日文的段跳过（编号要连续，见下）
                    jp_lines.append(
                        f"{len(jp_lines) + 1}\n"
                        f"{fmt_time(r['start'])} --> {fmt_time(r['end'])}\n{jp}\n"
                    )
                jp_out = os.path.join(ASR_DIR, stem + ".jpn.srt")
                with open(jp_out, "w", encoding="utf-8") as f:
                    f.write("\n".join(jp_lines))
                print(f"  写入 {len(jp_lines)} 条日文字幕 -> {jp_out}", flush=True)
            ok += 1

            pct = idx * 100.0 / total
            bar = "#" * int(pct / 5)
            el = int(time.time() - t_start)
            print(f"  {pct:3.0f}%|{bar:<20}| {idx}/{total} [{el // 60:02d}:{el % 60:02d}<00:00]", flush=True)

        _pj("translate", _seg_total, _seg_total, "完成")
        print(f"\n兼容模式翻译完成：成功 {ok} 个")
        if total_failed:
            # ★ v1.28.5：有句子没翻译出来就让本步失败 —— 以前一律 exit 0，
            #   界面显示「完成」，用户却在片子里找不到那几句话。
            print(f"[失败] 共 {total_failed} 句未能翻译，字幕不完整")
        # ★ 2026-12-10：翻译统计行（所有既有输出之后，默认永远输出）
        _emit_trstat(_seg_total, _trc["kept"], _trc["drop"])
        # ★ 2026-12-10：严格模式（默认 "0" = 现网行为不变）。写完 srt、
        #   打完 @@TRSTAT@@ 之后才退 3；=0 时完全走下面的老逻辑。
        if _TR_STRICT in ("1", "2"):
            _stx = _trstat_snapshot(_seg_total, _trc["kept"], _trc["drop"])
            if (_stx["kept"] + _stx["failed"] > 0 or _stx["ratio"] > 0
                    or (_TR_STRICT == "2" and _stx["kept"] > 0)):
                sys.exit(3)
        if total_failed:
            sys.exit(1)
        if ok == 0:
            sys.exit(1)
    finally:
        # ★ 2026-12-10：异常或中途 raise（如 >50% 失败）也补打统计行
        _emit_trstat(_seg_total, _trc["kept"], _trc["drop"])
        if _P[0] is not None:
            try:
                _P[0].terminate()
                _P[0].wait(timeout=5)
            except Exception:
                try:
                    _P[0].kill()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
