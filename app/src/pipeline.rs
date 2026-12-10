// pipeline.rs —— 四阶段流水线
//
// 对应 Python 版的四个脚本：
//   a_提取音频.py    → 0pre 里的 mp4/mkv 转成 flac
//   b_分离人声.py    → 读 0pre，分离出人声写 1audio
//   c_人声检测.py    → 读 1audio，VAD 切片写 2vad
//   d_语音识别.py    → 读 2vad，翻译写 3asr
//
// ⚠️ 为什么把四个阶段拆成四次 spawn_background，而不是一次跑完：
//
//   Reactor 的 LocalSender 是 !Send 的，不能 move 进后台闭包；
//   而 spawn_background 的闭包【只能返回一个消息】。
//   所以后台没法"边跑边发进度"。
//
//   拆成四次之后，每跑完一个阶段就回一条消息，update 里收到后
//   再 spawn 下一个阶段。这样每个阶段结束界面都能刷新一次，
//   而且能精确知道"现在卡在哪一步"。
//
//   代价是阶段之间的输出会分别到达（而不是连续的流），但这四个脚本
//   本来就是串行的，间隔只在一阶段结束时，可以接受。

use std::sync::{Arc, Mutex};

use crate::cancel::CancellationToken;

use crate::backend;

/// 每个阶段跑完回给界面的一条消息
pub struct StageResult {
    /// 阶段号 1..=4
    pub stage: usize,
    /// 子进程退出码；-1 表示我们自己判定失败（比如启动都失败了）
    pub code: i32,
    /// 这个阶段收集到的全部输出行
    pub lines: Vec<String>,
}

/// 四个脚本的文件名与阶段标题，顺序不能变。
///
/// 路径里带 `app/` —— 脚本装在子目录里（见 config::SCRIPTS_SUBDIR）。
/// 注意这里是【相对于工作目录】的路径，run_script 会把它和 work_dir 拼起来；
/// 而 Python 脚本内部的 "0pre" 之类仍然是相对工作目录（不是脚本目录），
/// 所以放子目录不影响它们读写数据。
pub const STAGES: [(usize, &str, &str); 4] = [
    (1, "app/a_提取音频.py", "第1步 提取音频"),
    (2, "app/c_人声检测.py", "第2步 人声检测(VAD)"),
    (3, "app/b_分离人声.py", "第3步 分离人声"),
    (4, "app/d_语音识别.py", "第4步 语音识别翻译"),
];

/// 运行模式（v1.20）：全量 / 精简 / 兼容。
///
/// 判定条件（只在启动时检测一次）：
///   · Full：N 卡显存 ≥ 8 GB
///   · Lite：N 卡显存 6~8 GB（int8 精简，仍走全量流水线）
///   · Compat：其余所有情况（无 N 卡 / 显存不足 6 GB）
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunMode {
    Full,
    Lite,
    Compat,
    /// ★ v1.40.9：云端模式 —— 兼容模式的流水线，但翻译走外部
    /// OpenAI 兼容端点（云端 API，或用户自己起的本地大模型）。
    /// 本地 1.8B 模型不启动，全程不占显存，老机器也能用。
    Cloud,
}

/// 兼容模式的流水线：SenseVoice 转写 + 内置 llama.cpp 翻译
/// （后者优先走 Vulkan，机器上没有 Vulkan 设备时才退回纯 CPU）。
///
/// 4 个阶段编号和全量模式一致，进度体系不用改：
///   1 提取音频（复用 a 脚本）
///   2 语音转写（Silero VAD + SenseVoice）
///   3 翻译（内置 llama.cpp + Hy-MT2-1.8B）
///   4 字幕整理（复用 e 脚本：时长上限 + 词表）
pub const STAGES_COMPAT: [(usize, &str, &str); 4] = [
    (1, "app/a_提取音频.py", "第1步 提取音频"),
    (2, "app/light_asr.py", "第2步 语音转写"),
    (3, "app/light_translate.py", "第3步 翻译"),
    (4, "rust:tidy", "第4步 字幕整理"),
];

/// 按模式取阶段表。
pub fn stages(mode: RunMode) -> &'static [(usize, &'static str, &'static str)] {
    match mode {
        // 云端模式和兼容模式共用同一套四步（区别只在第 3 步走不走远程）。
        RunMode::Compat | RunMode::Cloud => &STAGES_COMPAT,
        _ => &STAGES,
    }
}
// v1.7 调整了第 2、3 步的顺序：VAD 提前到分离之前。
// 理由：VAD 不需要人声就能做（在原始音频上检测语音活动），
// 而分离耗时和音频长度严格成正比。先圈出语音段再只分离那些段，
// 实测 12 分钟视频分离 65s→9.45s（省 85%），30 分钟音声 122s→52s（省 57%）。

use crate::config;
use crate::srt;

/// 枚举本机的显示适配器名称（AMD / Intel / NVIDIA）。
///
/// ★ 刻意【不调用 llama-server】：用户明确要求，llama 和翻译模型
///   只在「勾选兼容模式 + 点开始处理」时才启动。启动程序时调
///   `llama-server --list-devices` 会闪一个黑框，也违背这个要求。
///
/// 这里直接用 Win32 的 EnumDisplayDevicesW 枚举显卡名，纯 API 调用，
/// 不起进程、不加载模型。设备名的用途只有两个：状态栏显示、
/// 判断「有没有非 N 卡设备」。
pub fn detect_vulkan_devices() -> Vec<String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    // 【为什么改用 llama-server --list-devices】
    //
    //   原来用 EnumDisplayDevicesW 枚举 —— 它只列出「接了显示输出」的适配器。
    //   这台机器显示器插在 5070 上，AMD 核显没接输出，于是枚举不到它，
    //   副标题就写成了「RTX 5070 Vulkan 加速中」；可 light_translate.py 的
    //   pick_device() 走的是 llama.cpp，它明明能看到 AMD Radeon(TM) Graphics
    //   并把模型放上去 —— 界面和实际打架，用户一眼就看出来了。
    //
    //   现在两边同源：都问 llama.cpp（同一个 exe、同一份设备列表）。
    //   用 CREATE_NO_WINDOW 起，不会闪黑框；llama 目录不存在时返回空。
    let exe = std::path::PathBuf::from(config::work_dir())
        .join("llama")
        .join("llama-server.exe");
    if !exe.is_file() {
        return Vec::new();
    }

    let out = std::process::Command::new(&exe)
        .arg("--list-devices")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let Ok(out) = out else {
        return Vec::new();
    };

    // llama.cpp 有时把设备表打到 stderr，两头都收。
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    text.push_str(&String::from_utf8_lossy(&out.stderr));

    let mut devices: Vec<(String, u64)> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix("Vulkan") else {
            continue;
        };
        // "0: NVIDIA GeForce RTX 5070 (11943 MiB, 11175 MiB free)"
        let Some((_idx, tail)) = rest.split_once(':') else {
            continue;
        };
        // 名字后面跟着 "(总显存 MiB, 空闲 MiB free)"，要去掉。
        //   不能用 split('(') —— AMD 核显的名字里就有括号：
        //   "AMD Radeon(TM) Graphics (32147 MiB, 30539 MiB free)"，
        //   按第一个 '(' 切会得到 "AMD Radeon"，型号丢了。
        //   改成找【最后一个 " (" 且其后是数字】的位置。
        //
        //   顺手把总显存也解析出来：核显 / 独显的名字关键词有漏判
        //   （见下面 is_integrated 的注释），显存是兜底判据。
        let (name, total) = match tail.rfind(" (") {
            Some(i) if tail[i + 2..].starts_with(|c: char| c.is_ascii_digit()) => {
                let vram = tail[i + 2..]
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                (tail[..i].trim().to_string(), vram)
            }
            _ => (tail.trim().to_string(), 0),
        };
        if name.is_empty() {
            continue;
        }
        if !devices.iter().any(|(n, _)| n == &name) {
            devices.push((name, total));
        }
    }

    // 兼容模式「不吃 N 卡」：只要还有非 N 的 Vulkan 设备（核显 / AMD /
    // Intel），就只报它们。这和 light_translate.py 的 pick_device() 同序。
    let is_nvidia = |name: &str| {
        let low = name.to_lowercase();
        ["nvidia", "geforce", "rtx", "quadro", "tesla"]
            .iter()
            .any(|k| low.contains(k))
    };
    // 核显判定要和 Python 侧 integrated() 保持一致 —— 副标题里排第一个的
    // 就是 pick_device() 会选中的那块卡，两处说的必须是同一块。
    //
    // 【为什么独显排前（2026-10-20 用户纠正）】
    //   用户原话：「如果是 AMD 独显或者 intel 独显这些，还是优先选用独显的」。
    //   原来核显排第一，在 AMD / Intel 独显的机器上会放着独显不用。
    //   顺序：非 N 独显 → 核显 → （N 卡兜底，已在上面的 filter 里排除）。
    //
    //   判定规则见 light_translate.py 的 integrated()：名字里的强力信号优先
    //   （"780M" 是核显、"Iris Xe MAX" 是独显，纯关键词会判错），
    //   名字都没命中时才用显存兜底。
    let is_integrated = |name: &str, total: u64| -> bool {
        let low = name.to_lowercase();
        if [
            "rx ", "rx(", "radeon pro", "arc a", "arc b", "arc(tm) a", "arc(tm) b", "xe max",
            "quadro", "geforce", "rtx", "tesla",
        ]
        .iter()
        .any(|k| low.contains(k))
        {
            return false;
        }
        if [
            "uhd graphics",
            "iris",
            "vega",
            "radeon(tm) graphics",
            "radeon graphics",
            "780m",
            "760m",
            "740m",
            "680m",
            "660m",
        ]
        .iter()
        .any(|k| low.contains(k))
        {
            return true;
        }
        total > 16384
    };
    let mut non_nvidia: Vec<(String, u64)> = devices
        .iter()
        .filter(|(n, _)| !is_nvidia(n))
        .cloned()
        .collect();
    // 稳定排序：独显（false → 0）在前，核显（true → 1）在后。
    non_nvidia.sort_by_key(|(n, t)| u8::from(is_integrated(n, *t)));
    if non_nvidia.is_empty() {
        devices.into_iter().map(|(n, _)| n).collect()
    } else {
        non_nvidia.into_iter().map(|(n, _)| n).collect()
    }
}

/// 检测这台机器能不能用 CUDA。
///
/// 返回 (显示文本, 是不是 GPU, 显存 GB, 有没有 Vulkan, CUDA 卡名, Vulkan 设备名)。
///
/// 最后两项是给副标题用的，【两个都要留着】：
///   · 用户在界面里手动切到兼容模式时，副标题要写「<型号> Vulkan 加速中」，
///     可这时 CUDA 是好的 —— 光知道「走没走 CUDA」不够，得两套名字都有。
///   兼容模式下第一个字段被压成「兼容模式」四个字，型号不在里面，抠不出来。
///
/// 对应 Python 版的 _detect_device。它跑一小段 Python 去问 torch，
/// 因为「有没有 CUDA」只有装在这些脚本用的那个环境里才问得准 ——
/// 在本进程里猜、或者查注册表，都不如直接问 torch。
///
/// 注意这是【阻塞】的：torch 首次导入要 2~3 秒。所以调用方要放后台线程，
/// 不能直接在界面线程里调。
///
/// 模式判定（v1.20）：
///   · CUDA 且显存 ≥ 8.1 GB      → 全量模式（float16）
///   · CUDA 且显存 6~8.1 GB      → 精简模式（int8，仍是全量流水线）
///   · CUDA 但显存 < 6 GB        → 兼容模式
///   · 没有 CUDA 但有 Vulkan     → 兼容模式（走 llama.cpp）
///   · 什么都没有                → 兼容模式（纯 CPU）
/// 一次显卡探测的全部结论。
///
/// 为什么用结构体而不是继续堆元组：v1.30.4 起多带「厂商 / 显存来源 /
/// gfx 架构」三样东西，八元组已经到头，再加只会让调用点更难读。
#[derive(Debug, Clone, Default)]
pub struct DeviceInfo {
    /// 设备状态栏直接显示的文本
    pub text: String,
    /// 能不能走 GPU 流水线（当前含义：CUDA 可用）
    pub is_gpu: bool,
    /// 总显存 GB。0.0 = 读不出来 / 没有独立显存
    pub vram_gb: f64,
    /// 剩余显存 GB
    pub free_gb: f64,
    /// 有没有 Vulkan 设备（兼容模式用）
    pub has_vulkan: bool,
    /// CUDA / ROCm 侧的卡名
    pub cuda_name: String,
    /// Vulkan 设备名（副标题用）
    pub vulkan_name: String,
    /// 计算能力 SM（N 卡）；A 卡恒为 0.0
    pub cap: f64,
    /// 厂商：nvidia / amd / unknown（空串 = 老探针没报）
    pub vendor: String,
    /// 显存来源：dedicated（独立）/ shared（核显共享内存）/ unknown
    pub vram_kind: String,
    /// AMD 的 gfx 架构名（如 gfx1036）；N 卡为空
    pub arch: String,
}

impl DeviceInfo {
    /// 全量 / 精简这两条流水线【都】要求 NVIDIA。
    ///
    /// 识别层的 faster-whisper 走 CTranslate2，Windows 官方轮子只有 CUDA，
    /// 想要 HIP 得自己编译。所以 A 卡即使装了 ROCm 版 torch、分离能上 GPU，
    /// 识别仍然只能落回 CPU —— 「分离飞快 + 识别龟速」，整体反而更慢。
    pub fn nvidia_like(&self) -> bool {
        self.is_gpu && (self.vendor.is_empty() || self.vendor == "nvidia")
    }
}

/// 探测显卡：跑一小段 Python 去问 torch（「有没有 CUDA」只有装在脚本用的
/// 那个环境里才问得准），同时枚举 Vulkan 设备。
///
/// 注意这是【阻塞】的：torch 首次导入要 2~3 秒，调用方必须放后台线程。
///
/// 模式判定（v1.20 起）：
///   · CUDA 且显存 ≥ 8.1 GB      → 全量模式（float16）
///   · CUDA 且显存 6~8.1 GB      → 精简模式（int8，仍是全量流水线）
///   · CUDA 但显存 < 6 GB        → 兼容模式
///   · 没有 CUDA 但有 Vulkan     → 兼容模式（走 llama.cpp）
///   · 什么都没有                → 兼容模式（纯 CPU）
///
/// v1.30.4 修正（A 卡）：
///   · AMD 核显（APU）的 total_memory 报的是【共享内存】，本机实测
///     AMD Radeon(TM) Graphics 报 23.86 GB。当显存用的话，8 GB 门槛会被
///     误放行，用户一开全量模式就崩 —— 现在 A 卡只认注册表里的独立显存，
///     拿不到就记成 shared，并且由界面锁定兼容模式。
///   · A 卡的计算能力（SM）没有意义，一律报 0.0，不参与「老卡」判断。
///   · 剩余显存只对 N 卡问 nvidia-smi（WDDM 下 torch 的 mem_get_info
///     会把已占用算成可用，实测差 7 倍）。
pub fn detect_device() -> DeviceInfo {
    // 这段 Python 的缩进是语法的一部分，改的时候注意别动前面的空格。
    // 最外层不能有缩进。
    let code = r#"
import torch


def _dedicated_gb():
    # 注册表里记的是【独立显存】（64 位值）。核显（APU）通常没有这一项，
    # 或者只有一个很小的 BIOS 分配值。
    try:
        import winreg
        path = r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000'
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path)
        try:
            val, _ = winreg.QueryValueEx(key, 'HardwareInformation.qwMemorySize')
            return float(val) / (1024 ** 3)
        finally:
            winreg.CloseKey(key)
    except Exception:
        return 0.0


try:
    available = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if available else ''
    if not available:
        print('CPU')
    else:
        ver_cuda = getattr(torch.version, 'cuda', None) or ''
        ver_hip = getattr(torch.version, 'hip', None) or ''
        vendor = 'nvidia' if ver_cuda else ('amd' if ver_hip else 'unknown')
        gb = 0.0
        kind = 'unknown'
        arch = ''
        try:
            props = torch.cuda.get_device_properties(0)
        except Exception:
            props = None
        if props is not None:
            try:
                gb = props.total_memory / (1024 ** 3)
                kind = 'dedicated'
            except Exception:
                gb = 0.0
            if vendor == 'amd':
                arch = str(getattr(props, 'gcnArchName', '') or '')
        if vendor == 'amd':
            # ★ 本次修的 bug 就在这里。
            #   APU 的 total_memory 是"共享内存"（本机 23.86 GB），当显存用
            #   会让"≥8 GB 开全量模式"的门槛误放行。A 卡只认独立显存。
            ded = _dedicated_gb()
            looks_apu = ('Radeon(TM) Graphics' in name) or ('Radeon Graphics' in name)
            if 'RX ' not in name and ('Vega' in name or looks_apu or 'Graphics' in name):
                looks_apu = True
            if ded > 0.25 and not looks_apu:
                gb, kind = ded, 'dedicated'
            else:
                gb, kind = 0.0, 'shared'
        free_gb = 0.0
        cap = 0.0
        if vendor == 'nvidia':
            try:
                import subprocess as _sp
                _o = _sp.run(
                    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5)
                free_gb = float(_o.stdout.strip().splitlines()[0]) / 1024.0
            except Exception:
                try:
                    _fb, _ = torch.cuda.mem_get_info(0)
                    free_gb = _fb / (1024 ** 3)
                except Exception:
                    free_gb = 0.0
            # 计算能力（SM）：NVIDIA 从 cuDNN 9.10 起不再为 SM < 7.5 的架构
            # 提供 kernel，本程序自带的 torch 只编译了 sm_75 及以上。
            # 这里把 SM 一起报给界面，界面据此把模式锁到兼容模式并说明原因。
            try:
                _cc = torch.cuda.get_device_capability(0)
                cap = _cc[0] + _cc[1] / 10.0
            except Exception:
                cap = 0.0
        print('GPU:' + '|'.join([
            name,
            '%.1f' % gb,
            '%.1f' % free_gb,
            '%.1f' % cap,
            vendor,
            kind,
            arch,
        ]))
except Exception:
    print('ERROR')
"#;

    // Vulkan 设备枚举不依赖 torch，先做（llama-server 不在就返回空）。
    let vulkan = detect_vulkan_devices();
    let has_vulkan = !vulkan.is_empty();
    let vulkan_name = vulkan.join(" / ");

    match backend::run_python_inline(&config::python_exe(), code) {
        Ok(s) if s.starts_with("GPU:") => parse_gpu_line(&s, has_vulkan, vulkan_name),
        // 没有 CUDA：不再说「CPU 慢 50 倍」，而是走兼容模式。
        Ok(s) if s == "CPU" => {
            // 设备状态栏只写「兼容模式」四个字（用户明确要求）。
            // 型号在副标题里，状态栏只需说明"现在用的是哪个模式"。
            DeviceInfo {
                text: "兼容模式".to_string(),
                is_gpu: false,
                has_vulkan,
                vulkan_name,
                ..Default::default()
            }
        }
        Ok(other) => DeviceInfo {
            text: format!("未知（检测失败：{other}）"),
            is_gpu: false,
            has_vulkan,
            vulkan_name,
            ..Default::default()
        },
        Err(e) => {
            // 常见情况：解释器路径不对、torch 没装。
            // 截断一下，别让一整条 traceback 把状态栏撑爆。
            let mut msg = e.replace(['\r', '\n'], " ");
            if msg.chars().count() > 80 {
                msg = msg.chars().take(80).collect::<String>() + "…";
            }
            DeviceInfo {
                text: format!("未知（{msg}）"),
                is_gpu: false,
                has_vulkan,
                vulkan_name,
                ..Default::default()
            }
        }
    }
}

/// 解析探针打印的 `GPU:` 行。
///
/// 格式：`GPU:<名字>|<总显存GB>|<剩余显存GB>|<SM>|<厂商>|<显存来源>|<gfx架构>`
/// 后三段是 v1.30.4 加的；老格式（只有前四段）按「未知」处理，
/// 行为与改动前完全一致。
///
/// 单独抽出来是为了能写单元测试 —— 这段判定决定了「用户会不会被塞进
/// 全量模式然后崩」，靠肉眼 review 不够。
pub(crate) fn parse_gpu_line(s: &str, has_vulkan: bool, vulkan_name: String) -> DeviceInfo {
    let rest = s[4..].trim();
    let parts: Vec<&str> = rest.split('|').collect();
    let name = parts.first().map(|v| v.trim()).unwrap_or("");
    let num = |i: usize| -> f64 {
        parts
            .get(i)
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    let at = |i: usize| -> String {
        parts
            .get(i)
            .map(|v| v.trim().to_string())
            .unwrap_or_default()
    };
    let vram = num(1);
    let free_gb = num(2);
    // 计算能力：7.5 = Turing。低于它是 Pascal / Maxwell / Volta，
    // 自带 torch（cu128 + cuDNN 9.19）在这些卡上会直接抛异常。
    let cap = num(3);
    let vendor = at(4).to_lowercase();
    let vram_kind = at(5).to_lowercase();
    let arch = at(6);
    let arch_old = cap > 0.0 && cap < 7.5;
    let amd = vendor == "amd";
    let shared = vram_kind == "shared";
    // 阈值和 settings.py 的 _NEED_F16_MIB（8289 MiB）保持一致：
    // float16 峰值 4265 + 基线 3000 + 预留 1024 = 8289 MiB ≈ 8.1 GB
    let lite = vram > 0.0 && vram < 8.1;
    let text = if amd || shared {
        // A 卡只走兼容模式（原因见 DeviceInfo::nvidia_like）；
        // 共享内存（核显）不算显存，同样没有资格开全量/精简。
        "兼容模式".to_string()
    } else if arch_old {
        // 老卡能跑，但只能在 CPU 上跑；兼容模式就是纯 CPU 设计，
        // 比「全量模式 + CPU」快得多，所以直接引导过去。
        format!("显卡太老（{name}），请用兼容模式")
    } else if vram > 0.0 && vram * 1024.0 < 5888.0 {
        "兼容模式".to_string()
    } else if name.is_empty() {
        "GPU（已启用 CUDA）".to_string()
    } else if lite {
        format!("GPU：{name}（{vram:.1} GB 显存 · 精简模式）")
    } else {
        format!("GPU：{name}（已启用 CUDA）")
    };
    DeviceInfo {
        text,
        is_gpu: true,
        vram_gb: vram,
        free_gb,
        has_vulkan,
        cuda_name: name.to_string(),
        vulkan_name,
        cap,
        vendor,
        vram_kind,
        arch,
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;

    #[test]
    fn nvidia_big_card_stays_full_mode() {
        // 本机实测输出
        let d = parse_gpu_line(
            "GPU:NVIDIA GeForce RTX 5070|11.9|5.3|12.0|nvidia|dedicated|",
            false,
            String::new(),
        );
        assert!(d.is_gpu);
        assert!(d.nvidia_like());
        assert_eq!(d.vendor, "nvidia");
        assert_eq!(d.vram_kind, "dedicated");
        assert!((d.vram_gb - 11.9).abs() < 1e-9);
        assert!(d.text.contains("已启用 CUDA"));
    }

    #[test]
    fn amd_apu_shared_memory_is_not_vram() {
        // ★ 本次修的 bug：核显的共享内存曾被当成 23.86 GB 显存，
        //   8 GB 门槛误放行 → 全量模式一跑就崩。
        let d = parse_gpu_line(
            "GPU:AMD Radeon(TM) Graphics|0.0|0.0|0.0|amd|shared|gfx1036",
            true,
            "AMD Radeon(TM) Graphics".to_string(),
        );
        assert!(!d.nvidia_like());
        assert_eq!(d.vram_gb, 0.0);
        assert_eq!(d.vendor, "amd");
        assert_eq!(d.vram_kind, "shared");
        assert_eq!(d.arch, "gfx1036");
        assert_eq!(d.text, "兼容模式");
        assert!(d.has_vulkan);
    }

    #[test]
    fn amd_dedicated_card_also_compat() {
        // A 卡独显（RX 9070 之类）分离能上 GPU，但识别层的 CTranslate2
        // 在 Windows 只有 CUDA 轮子，所以仍然只给兼容模式。
        let d = parse_gpu_line(
            "GPU:AMD Radeon RX 9070 XT|15.9|15.1|0.0|amd|dedicated|gfx1201",
            true,
            String::new(),
        );
        assert!(!d.nvidia_like());
        assert_eq!(d.text, "兼容模式");
    }

    #[test]
    fn old_format_without_vendor_still_works() {
        // 老探针只打印四段：不能因为少了厂商字段就判成 A 卡。
        let d = parse_gpu_line("GPU:NVIDIA GeForce RTX 3060|11.9|9.8|8.6", false, String::new());
        assert_eq!(d.vendor, "");
        assert_eq!(d.vram_kind, "");
        assert!(d.nvidia_like());
        assert!(d.text.contains("已启用 CUDA"));
    }

    #[test]
    fn old_low_memory_card_falls_back_to_compat() {
        let d = parse_gpu_line("GPU:NVIDIA GeForce GTX 1650|3.9|3.0|7.5", false, String::new());
        assert_eq!(d.text, "兼容模式");
    }

    #[test]
    fn old_arch_card_is_blocked() {
        let d = parse_gpu_line("GPU:NVIDIA GeForce GTX 1080|7.9|7.0|6.1", false, String::new());
        assert!(d.text.contains("显卡太老"));
    }

    #[test]
    fn shared_memory_from_unknown_vendor_is_not_vram() {
        // 没报厂商但报了「共享」时同样挡掉。
        let d = parse_gpu_line("GPU:Intel(R) UHD Graphics|16.0|15.0|0.0||shared|", false, String::new());
        assert_eq!(d.text, "兼容模式");
    }
}

/// 第4步之后的纯文本整理：调用 app/e_字幕整理.py。
///
/// ★ 刻意【不占阶段编号、不进进度体系】。
///   现有进度条 / ETA 是按 4 个阶段 + 实测权重 + 语音时长成本模型
///   一点点校准出来的（见 ui.rs 里那一大段注释），多一个阶段就要
///   重算所有权重和 stage_ratio，风险高而收益为零 —— 整理只是几百
///   毫秒的文本处理。
///   所以它作为 finalize 之前的一个后台小任务存在：
///   第4步跑完（进度 100%）→ 整理字幕 → 改名归位。
///
/// 失败也【不阻断收尾】：字幕本身是好的，只是没整理。宁可报告
/// 「整理失败」让字幕原样落地，也不要因此丢掉已经跑了几十分钟的结果。
pub fn tidy_subtitles() -> Vec<String> {
    // v1.21：字幕整理改为纯 Rust（srt.rs），不再 spawn Python。
    // 逻辑与 e_字幕整理.py 一致：时长上限 + 不压下一句 + 最少 0.4 秒 + 词表。
    let app_dir = std::path::Path::new(config::work_dir()).join("app");
    let asr_dir = config::dir_asr();
    let mut lines = srt::tidy_dir(std::path::Path::new(&asr_dir), &app_dir);
    lines.push("[整理] 字幕时间轴整理完成（Rust）".to_string());
    lines
}

/// 字幕收尾：把 3asr\ 里生成的字幕改名成 `<原名>.chs.srt`，
/// 并且按用户选择决定放到视频旁边还是留在 3asr\。返回日志行。
///
/// 对应 Python 版的 _finalize_subtitles。几个关键点必须保持一致：
///
///   1. 【`.chs.srt` 这个扩展名不能改】。PotPlayer 这类播放器靠语言代码
///      识别外挂字幕，`_中文字幕.srt` 这种名字它不认，不会自动加载。
///      这是实际踩过的坑：字幕生成了但播放器不自动显示。
///
///   2. 3asr\ 里生成的文件名可能带着 `_中文字幕` 或 `_(Vocals)...` 后缀，
///      要剥掉才能和视频文件名对上。对不上就找不到该把字幕放哪儿。
///
///   3. 找不到对应视频的字幕【留在 srt_dir】但同样改名 —— 不能丢。
///
/// `dest_dir` 是【不勾选「放视频旁边」时】字幕的归宿。它来自界面上那个
/// 输出目录，用户可以改（比如改到别的盘）。留空则用默认的 3asr\。
/// 3asr 里是否已有【本次运行新产出】的字幕（任意语言后缀都算）。
///
/// 用途：给 worker 做「产物兜底」。
///
/// 实测（v1.25，1 小时视频，RTX 3060 Laptop）：第 4 步 whisper 已经正常
/// 写完字幕并打印「处理完成，保存至 ...」，然后 Python 在退出清理阶段崩在
/// C++ 析构里，退出码 0xC0000409（-1073740791）。按退出码一刀切判失败的话，
/// 用户白等 17 分钟、字幕明明躺在 3asr 里，却被告知「失败」而且不会被搬到
/// 视频旁边 —— 这一小时就白等了。
///
/// `since` 是这个文件的处理开始时刻：只有【修改时间晚于它】的字幕才算数，
/// 否则上一轮留下的同名旧字幕会让真失败被误判成成功（千问评审第 1、2 条）。
///
/// 匹配故意宽松但有边界：
///   - 前缀匹配 stem（分离后的人声名是 `<stem>_(Vocals)`，不是精确相等）
///   - 但 stem 后面必须紧跟 `_` / `.` / 字符串结尾，否则 `abc` 会误吃 `abc2.chs.srt`
///   - 文件要大于 32 字节，排除 0 字节残废文件
pub fn has_any_subtitle_for(file: &str, since: std::time::SystemTime) -> bool {
    has_any_subtitle_for_in(&crate::config::dir_asr(), file, since)
}

/// 同 [`has_any_subtitle_for`]，但目录由调用方给。
///
/// 拆出这一层纯粹是为了可测：生产路径的目录来自 `config::dir_asr()`，
/// 而那个函数背后是 `OnceLock`（第一次取到就固定），单元测试里改
/// `ASMR_DATA_DIR` 根本影响不到它 —— 只能把目录当参数传进来。
pub fn has_any_subtitle_for_in(dir: &str, file: &str, since: std::time::SystemTime) -> bool {
    let stem = std::path::Path::new(file)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if stem.is_empty() {
        return false;
    }
    let lower = stem.to_lowercase();
    let entries = match std::fs::read_dir(std::path::Path::new(dir)) {
        Ok(e) => e,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let name = match p.file_name() {
            Some(n) => n.to_string_lossy().to_lowercase(),
            None => continue,
        };
        // 产物可能是 .srt 也可能是 .ass（用户在「输出字幕格式」里选的那个）。
        // 只认 .srt 的话，选「仅 ASS」时这一层兜底永远判「没有产物」，
        // 于是脚本明明成功、界面却报失败并把文件重跑一遍。
        if !(name.ends_with(".srt") || name.ends_with(".ass")) || !name.starts_with(&lower) {
            continue;
        }
        // `abc` 不能吃掉 `abc2.chs.srt`
        let rest = &name[lower.len()..];
        if !rest.is_empty() && !rest.starts_with('_') && !rest.starts_with('.') {
            continue;
        }
        let m = match p.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if m.len() <= 32 {
            continue;
        }
        // 必须比本次处理的开始时刻新 —— 这是「不是上一轮残留」的唯一证据
        match m.modified() {
            Ok(mt) if mt >= since => return true,
            _ => continue,
        }
    }
    false
}

/// 老签名（只出 SRT）—— app/src/ui.rs 那个 WinUI 界面还在调它。
///
/// 那个界面从 v1.25 起就废弃了（真程序是 `_proto_egui`），但它是
/// srt / pipeline 单测唯一能跑的地方（`cargo test` 在 app/ 里），
/// 所以这里留一个默认 SRT 的转发，把两边的签名都保住。
pub fn finalize_subtitles(files: &[String], copy_to_video: bool, dest_dir: &str) -> Vec<String> {
    finalize_subtitles_with(
        files,
        copy_to_video,
        dest_dir,
        crate::srt::SubFmt::Srt,
    )
}

/// 收尾并归位，按 `fmt` 决定产出 SRT / ASS / 两个都要。
pub fn finalize_subtitles_with(
    files: &[String],
    copy_to_video: bool,
    dest_dir: &str,
    fmt: crate::srt::SubFmt,
) -> Vec<String> {
    finalize_subtitles_opt(files, copy_to_video, dest_dir, fmt, false)
}

/// 完整签名：多一个「是否把字幕封装进原视频」的开关。
///
/// `embed_soft` 与 `fmt` 是**正交**的：
///   · fmt    决定生成什么字幕文件（srt / ass / 两个都要）
///   · embed  决定要不要额外把这些字幕封装进视频容器
/// 所以没有把 embed 做成 SubFmt 的第四个变体 —— 否则「SRT+ASS+封装」
/// 这类组合就要膨胀成指数级的枚举。
pub fn finalize_subtitles_opt(
    files: &[String],
    copy_to_video: bool,
    dest_dir: &str,
    fmt: crate::srt::SubFmt,
    embed_soft: bool,
) -> Vec<String> {
    // 源目录永远是 3asr\（四个脚本把字幕生成在那儿，改不了）；
    // 目标目录才是用户可以改的那个。
    let src = config::dir_asr();
    let dst = if dest_dir.trim().is_empty() {
        src.clone()
    } else {
        dest_dir.trim().to_string()
    };
    finalize_subtitles_fmt(&src, &dst, files, copy_to_video, fmt, embed_soft)
}



/// 旧签名（只出 SRT）—— 单元测试走这条，语义就是「和加 ASS 之前完全一样」。
#[cfg(test)]
fn finalize_subtitles_in(
    srt_dir: &str,
    dest_dir: &str,
    files: &[String],
    copy_to_video: bool,
) -> Vec<String> {
    finalize_subtitles_fmt(
        srt_dir,
        dest_dir,
        files,
        copy_to_video,
        crate::srt::SubFmt::Srt,
        false,
    )
}

/// 实际的收尾逻辑。
///
///   srt_dir  —— 【源】：四个脚本把字幕生成在这儿（永远是 3asr\），从这里扫。
///   dest_dir —— 【目标】：不勾选「放视频旁边」时字幕的去处。用户可以改。
///
/// 两个都作为参数传进来是为了能写单元测试 —— 测的时候给临时目录，
/// 不会碰到真实的 3asr\。
fn finalize_subtitles_fmt(
    srt_dir: &str,
    dest_dir: &str,
    files: &[String],
    copy_to_video: bool,
    fmt: crate::srt::SubFmt,
    embed_soft: bool) -> Vec<String> {
    let mut logs = Vec::new();
    // ASS 单独计数：「SRT 搬成功了、ASS 没写出来」不属于整个文件失败，
    // 混进 failed 里会让总结说假话。
    let (mut ass_ok, mut ass_bad) = (0usize, 0usize);
    let (mut lrc_ok, mut lrc_bad) = (0usize, 0usize);

    if !std::path::Path::new(srt_dir).is_dir() {
        logs.push(format!("[字幕] 找不到目录 {srt_dir}"));
        return logs;
    }

    // 文件名去扩展名 -> 完整路径。用来把字幕和视频对上。
    let mut video_map: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for f in files {
        let base = std::path::Path::new(f)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let stem = std::path::Path::new(&base)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        video_map.insert(stem, f.clone());
    }

    let entries = match std::fs::read_dir(&srt_dir) {
        Ok(e) => e,
        Err(e) => {
            logs.push(format!("[字幕] 读不了 {srt_dir}: {e}"));
            return logs;
        }
    };

    let mut moved = 0usize;
    let mut kept = 0usize;
    let mut failed = 0usize;

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let fname = match path.file_name() {
            Some(n) => n.to_string_lossy().to_string(),
            None => continue,
        };
        if !fname.to_lowercase().ends_with(".srt") {
            continue;
        }

        // 【护栏】超长文件名直接跳过。
        //
        //   Windows 的旧路径上限是 260；目录已经占掉 100 多字符，文件名
        //   一旦超过 ~200，open/copy 全是 os error 123。历史上那个滚雪球
        //   的 `.chs.chs...` 就撞上了。跳过它，别让它把整轮整理带崩。
        if fname.chars().count() > 200 {
            logs.push(format!(
                "[字幕] 跳过超长文件名（{} 字符，疑似历史残留）",
                fname.chars().count()
            ));
            continue;
        }

        // 剥掉 _中文字幕 / _(Vocals)... 后缀
        let mut stem = fname[..fname.len() - 4].to_string();
        if let Some(rest) = stem.strip_suffix("_中文字幕") {
            stem = rest.to_string();
        }
        if let Some(pos) = stem.find("_(Vocals)") {
            stem.truncate(pos);
        }

        // 【幂等】把已有的 .chs 一并剥掉。
        //
        //   不剥的话：`bgm_test.chs.srt` 会被当成 stem=`bgm_test.chs`，
        //   目标名又拼成 `bgm_test.chs.chs.srt`。当「字幕留在 3asr」且
        //   输出目录也是 3asr 时，这就是原地改名 —— 每跑一轮多一级
        //   `.chs`，实测滚到 252 个字符、超出 MAX_PATH，之后每轮整理
        //   都报 os error 123，还把这一轮真正要搬的字幕一起拖下水。
        // 【语言代码】先摘出来，最后按原语言拼回目标名。
        //
        //   `xxx.chs.srt` → stem=`xxx`，lang=chs
        //   `xxx.jpn.srt` → stem=`xxx`，lang=jpn
        //
        //   兼容模式勾了「额外生成日文字幕」时会多出 `.jpn.srt`，
        //   不认它的话会被改成 `xxx.jpn.chs.srt` —— 播放器认不出这是字幕。
        let mut lang = "chs";
        if stem.to_lowercase().ends_with(".jpn") {
            stem.truncate(stem.len() - 4);
            lang = "jpn";
        }
        while stem.to_lowercase().ends_with(".chs") {
            stem.truncate(stem.len() - 4);
        }

        // 决定目标位置
        //
        //   勾选「放视频旁边」 → 视频所在目录
        //   不勾选             → dest_dir（界面上那个输出目录，用户可以改）
        //
        // 注意不勾选时【不要】用 srt_dir —— 那是源目录（3asr），
        // 用户改输出目录就是为了把字幕放到别处去。
        let (dst_dir, matched) = match video_map.get(&stem) {
            Some(video_path) => {
                if copy_to_video {
                    let d = std::path::Path::new(video_path)
                        .parent()
                        .map(|p| p.to_string_lossy().to_string())
                        .unwrap_or_else(|| srt_dir.to_string());
                    (d, true)
                } else {
                    (dest_dir.to_string(), true)
                }
            }
            // 找不到对应视频 -> 同样放 dest_dir，不要丢在源目录里
            None => (dest_dir.to_string(), false),
        };

        let dst_srt = format!(r"{dst_dir}\{stem}.{lang}.srt");
        let dst_ass = format!(r"{dst_dir}\{stem}.{lang}.ass");
        let path_str = path.to_string_lossy().to_string();
        let src_is_dst_srt = dst_srt == path_str;

        // ── ① 要 ASS 的话，趁 SRT 还在，先把它转出来 ──
        //
        //   ASS 的内容完全来自这份 SRT（同一批 Cue + 一套固定样式），
        //   所以必须在「搬走 / 删掉 SRT」之前做。
        let mut ass_written = false;
        if fmt.want_ass() {
            match crate::srt::read_srt(&path) {
                Ok(cues) if !cues.is_empty() => {
                    if dst_ass != path_str && std::path::Path::new(&dst_ass).exists() {
                        let _ = std::fs::remove_file(&dst_ass);
                    }
                    match crate::srt::write_ass(std::path::Path::new(&dst_ass), &cues) {
                        Ok(_) => {
                            ass_written = true;
                            ass_ok += 1;
                            logs.push(format!(
                                "[字幕] {fname} → {stem}.{lang}.ass（黑体白字黑描边，底部居中）"
                            ));
                        }
                        Err(e) => {
                            ass_bad += 1;
                            logs.push(format!("[字幕] {fname} 生成 ASS 失败: {e}"));
                        }
                    }
                }
                Ok(_) => {
                    ass_bad += 1;
                    logs.push(format!("[字幕] {fname} 解析出 0 条字幕，跳过 ASS"));
                }
                Err(e) => {
                    ass_bad += 1;
                    logs.push(format!("[字幕] {fname} 读不出内容: {e}"));
                }
            }
        }

        // ── ①b 要 LRC 的话，同样从这份 SRT 转出来 ──
        //
        //   LRC 和 SRT/ASS 是【正交】的：前者给音乐播放器显示同步歌词，
        //   后者给视频播放器挂字幕。同一批音频两个都要是很正常的需求
        //   （所以有人在申请）。因此它不占 SubFmt 的选项位，单独一个开关。
        //
        //   和 ASS 一样，必须在「搬走 / 删掉 SRT」之前做。
        // LRC 不影响 SRT 的去留（它只是额外产物），所以这里不用它的结果
        let mut _lrc_written = false;
        if fmt.want_lrc() {
            let dst_lrc = format!(r"{dst_dir}\{stem}.{lang}.lrc");
            match crate::srt::read_srt(&path) {
                Ok(cues) if !cues.is_empty() => {
                    if dst_lrc != path_str && std::path::Path::new(&dst_lrc).exists() {
                        let _ = std::fs::remove_file(&dst_lrc);
                    }
                    match crate::srt::write_lrc(std::path::Path::new(&dst_lrc), &cues) {
                        Ok(_) => {
                            _lrc_written = true;
                            lrc_ok += 1;
                            logs.push(format!(
                                "[字幕] {fname} → {stem}.{lang}.lrc（逐行歌词）"
                            ));
                        }
                        Err(e) => {
                            lrc_bad += 1;
                            logs.push(format!("[字幕] {fname} 生成 LRC 失败: {e}"));
                        }
                    }
                }
                Ok(_) => {
                    lrc_bad += 1;
                    logs.push(format!("[字幕] {fname} 解析出 0 条字幕，跳过 LRC"));
                }
                Err(e) => {
                    lrc_bad += 1;
                    logs.push(format!("[字幕] {fname} 读不出内容，跳过 LRC: {e}"));
                }
            }
        }

        // ── ② 清掉「另一种格式」的旧产物 ──
        //
        //   用户从「SRT + ASS」改回「仅 SRT」时，上一次写的 .ass 还躺在
        //   视频旁边 —— 播放器优先加载 ASS，界面上看就是「我改了选项，
        //   字幕却一点没变」。反方向同理，所以两个方向都清。
        let mut stale: Vec<String> = Vec::new();
        if !fmt.want_ass() {
            stale.push(dst_ass.clone());
            let in_src = format!(r"{srt_dir}\{stem}.{lang}.ass");
            if in_src != dst_ass {
                stale.push(in_src);
            }
        }
        //   ⚠️ `&& ass_written` 这一条是安全底线（千问评审指出的真 bug）：
        //      只出 ASS 时，如果 ASS 因为读不出 SRT / 写盘失败而没生成成功，
        //      这里再把视频旁那份旧 .srt 删掉，用户就一个字幕都没有了 ——
        //      而 3asr 里的源 SRT 紧接着还会被 purge 清掉，彻底没救。
        if !fmt.want_srt() && !src_is_dst_srt && ass_written {
            stale.push(dst_srt.clone());
        }
        for sp in stale {
            if sp == path_str {
                continue; // 别把当前这份唯一的字幕删了
            }
            if std::path::Path::new(&sp).is_file() {
                let _ = std::fs::remove_file(&sp);
            }
        }

        // ── ③ 只出 ASS：SRT 使命完成，删掉它 ──
        //
        //   留着的话 3asr 里会同时有 .srt 和 .ass，下一轮收尾又把那份 srt
        //   当输入重转一遍 —— 幂等但白费事，用户也只该看到一份产物。
        //   ASS 没写成时绝不能删，否则这个文件就彻底没有字幕了。
        if !fmt.want_srt() {
            if ass_written {
                let _ = std::fs::remove_file(&path);
                moved += 1;
            } else {
                kept += 1;
                logs.push(format!("[字幕] {fname} 只保留了 SRT（ASS 没生成成功）"));
            }
            continue;
        }

        // 目标已存在就先删掉 —— rename 在 Windows 上不会覆盖
        if !src_is_dst_srt && std::path::Path::new(&dst_srt).exists() {
            let _ = std::fs::remove_file(&dst_srt);
        }
        if src_is_dst_srt {
            continue; // 已经是目标名了
        }

        match std::fs::rename(&path, &dst_srt) {
            Ok(_) => {
                if matched {
                    moved += 1;
                    logs.push(format!(
                        "[字幕] {fname} → {}{}",
                        if copy_to_video { "视频目录\\" } else { "3asr\\" },
                        std::path::Path::new(&dst_srt)
                            .file_name()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_default()
                    ));
                } else {
                    kept += 1;
                    logs.push(format!("[字幕] {fname} → {stem}.{lang}.srt（无对应视频，放进输出目录）"));
                }
            }
            Err(e) => {
                // rename 跨卷会失败，退回复制 + 删除
                match std::fs::copy(&path, &dst_srt) {
                    Ok(_) => {
                        let _ = std::fs::remove_file(&path);
                        moved += 1;
                        logs.push(format!("[字幕] {fname} → {stem}.{lang}.srt（跨卷复制）"));
                    }
                    Err(e2) => {
                        failed += 1;
                        logs.push(format!("[字幕] {fname} 处理失败: {e} / {e2}"));
                    }
                }
            }
        }
    }

    let mut summary = format!(
        "[字幕] 完成：移到视频旁 {moved} 个，放进输出目录 {kept} 个，失败 {failed} 个"
    );
    if fmt.want_ass() {
        summary.push_str(&format!("；ASS 生成 {ass_ok} 个、失败 {ass_bad} 个"));
    }
    if fmt.want_lrc() {
        summary.push_str(&format!("；LRC 生成 {lrc_ok} 个、失败 {lrc_bad} 个"));
    }
    logs.push(summary);

    // ── ④ 软字幕：把字幕封装进原视频 ──
    //
    //   放在最后做，因为前面所有步骤都只是「整理文件」，失败了不影响别的；
    //   封装要跑 ffmpeg、可能很慢（大文件几十秒），放在最后不会拖累前面的
    //   搬字幕。而且它需要「字幕已经落到最终位置」——只有到这一步才知道
    //   每个视频旁边到底有没有字幕、叫什么名。
    if embed_soft {
        logs.extend(embed_softsubs(srt_dir, dest_dir, fmt, &video_map));
    } else {
        // ★ v1.29.1：开关【关掉】时也要清掉上次强杀留下的 .tmp 半成品。
        //
        //   不清的话，用户取消过一次、或程序被强杀，目录里就永远躺着一个
        //   `xxx（软字幕）.tmp.mp4` —— 几 GB 的垃圾，而且下次再开开关时
        //   ffmpeg 可能因为同名文件存在而报错。
        //   注意：这里【只】删 .tmp，绝不删已经完成的正经软字幕 ——
        //   用户只是暂时关掉开关，不代表想删掉已生成的文件。
        let cleaned = crate::softsub::cleanup_tmp_files(dest_dir, files);
        for c in cleaned {
            logs.push(c);
        }
    }
    logs
}

/// 为每个视频找它旁边的中文字幕，封装进去。
///
/// 只处理**确实匹配到视频**的条目 —— 找不到视频的字幕（被放进输出目录的
/// 那些）没有可封装的载体，跳过并说明原因。
fn embed_softsubs(
    srt_dir: &str,
    dest_dir: &str,
    fmt: crate::srt::SubFmt,
    video_map: &std::collections::HashMap<String, String>,
) -> Vec<String> {
    let mut logs = Vec::new();
    let mut ok = 0usize;
    let mut skip = 0usize;
    let mut bad = 0usize;

    for (stem, video) in video_map {
        // 字幕的最终位置：视频旁边（这是收尾的默认落点）
        let video_dir = std::path::Path::new(video)
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| srt_dir.to_string());

        // 字幕可能落在这三个地方，都要找：
        //   ① 视频旁边（勾了「放视频旁边」时的落点，也是默认）
        //   ② dest_dir（不勾「放视频旁边」时用户指定的输出目录）
        //   ③ srt_dir（3asr 源目录，理论上收尾后不该还有，兜底）
        let candidates = [
            format!(r"{video_dir}\{stem}.chs.ass"),
            format!(r"{video_dir}\{stem}.chs.srt"),
            format!(r"{dest_dir}\{stem}.chs.ass"),
            format!(r"{dest_dir}\{stem}.chs.srt"),
            format!(r"{srt_dir}\{stem}.chs.ass"),
            format!(r"{srt_dir}\{stem}.chs.srt"),
        ];
        // fmt 决定实际该找哪个：只出 ASS 时别拿 SRT 去封装
        let sub = candidates
            .iter()
            .find(|p| {
                let is_ass = p.to_lowercase().ends_with(".ass");
                let exists = std::path::Path::new(p).is_file();
                exists && if is_ass { fmt.want_ass() } else { fmt.want_srt() }
            })
            .cloned();

        let Some(sub) = sub else {
            skip += 1;
            logs.push(format!("[软字幕] {stem} 没有可用的字幕文件，跳过"));
            continue;
        };

        let lang = crate::softsub::lang_tag_of(&sub);
        let out = crate::softsub::embed(video, &sub, lang);
        if out.out_path.is_some() {
            ok += 1;
        } else {
            // 「纯音频不能封装」是预期内的正常情况，单独计数免得总结说假话
            if out.message.contains("纯音频") || out.message.contains("跳过") {
                skip += 1;
            } else {
                bad += 1;
            }
        }
        logs.push(out.message);
    }

    logs.push(format!(
        "[软字幕] 完成：封装成功 {ok} 个，跳过 {skip} 个，失败 {bad} 个"
    ));
    logs
}

/// 把用户选的文件准备到 0pre\ 里，返回 (就绪数, 日志行)。
///
/// 对应 Python 版的 _prepare_0pre。两个要点：
///
///   1. 【优先用硬链接】。Python 版用的是 os.link，失败才 shutil.copy2。
///      这是为了不复制几 GB 的视频文件 —— 硬链接在同一卷上是瞬间完成的，
///      而且不占额外空间。跨卷（比如视频在 H: 而工作目录在 D:）时会失败，
///      那就回退到真复制。
///
///   2. 0pre 里的旧文件必须先清掉，否则上一轮残留的会混进来一起处理。
///      Python 版是在主线程先清的，这里一并做掉。
/// 不关心取消的调用走这里（单元测试用）。
/// 界面实际调的是下面那个可以取消的版本。
#[allow(dead_code)]
pub fn prepare_0pre(files: &[String]) -> Result<(usize, Vec<String>), String> {
    prepare_0pre_cancellable(files, &|| false)
}

/// 登记要处理的源文件，不复制视频。
///
/// ★ 这里【不再复制文件】，只把源路径写进工作目录下的 `_input.txt`，
///   然后由 `a_提取音频.py` 直接读那些源文件、把 flac 写进 0pre。
///
/// 为什么改：
///   原来是"优先硬链接、不行就真复制"。硬链接只能在同一卷内用，而视频
///   常常在别的盘（H:\迅雷下载），程序却在 D:\ —— 跨盘必然退化成真复制，
///   一次几 GB、要好几分钟。而这些视频本来就在硬盘上，再复制一份纯属浪费。
///
///   现在视频留在原地，只有 flac（本来就要生成的中间产物）落在 0pre。
///
/// 为什么清单文件放在【工作目录根】而不是 0pre 里：
///   `b_分离人声.py` 用的是 `separator.separate(0pre目录)` —— 整个目录扫，
///   不看扩展名。清单要是放进 0pre，会被它当成音频文件去处理。
///
/// `cancelled` 参数保留是为了不动调用方。现在这一步只剩写一个小文本文件，
/// 快到来不及取消（真正耗时的复制已经没有了）。
pub fn prepare_0pre_cancellable(
    files: &[String],
    cancelled: &dyn Fn() -> bool,
) -> Result<(usize, Vec<String>), String> {
    let pre = config::dir_pre();
    std::fs::create_dir_all(&pre).map_err(|e| format!("建不出 {pre}: {e}"))?;

    let mut logs = Vec::new();

    // 清空 0pre：里面有上一轮留下的 flac
    let mut cleaned = 0usize;
    if let Ok(rd) = std::fs::read_dir(&pre) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && std::fs::remove_file(&p).is_ok() {
                cleaned += 1;
            }
        }
    }
    if cleaned > 0 {
        logs.push(format!("  [准备] 清掉了 0pre 里 {cleaned} 个旧文件"));
    }

    if cancelled() {
        logs.push("  [准备] 已取消".to_string());
        return Ok((0, logs));
    }

    // 写源文件清单（每行一个绝对路径，UTF-8 —— 路径里会有中文）
    let list_path = format!(r"{}\_input.txt", config::data_dir());
    let mut content = String::new();
    for f in files {
        content.push_str(f);
        content.push('\n');
    }

    if let Err(e) = std::fs::write(&list_path, &content) {
        return Err(format!("写不了 {list_path}: {e}"));
    }

    let mut registered = 0usize;
    // ★ v1.29.1：这里必须检查源文件是否存在。
    //
    //   踩过的坑（用户实测）：
    //     他先把原片删了（只留已经封装好的「（软字幕）.mp4」），但队列里
    //     还残留着旧路径。原来的实现不看文件在不在，照样往清单里写、照样
    //     报「1 个文件已就绪」，然后到第 1 步 Python 才发现文件没了，
    //     以退出码 1 中止 —— 【整个队列】停在第一个文件上，后面排队的
    //     全都不跑了。用户看到的是「第1步失败，流水线中止」，很吓人。
    //
    //   改成：准备阶段就查，不存在就记一条明确的日志并【跳过这个文件】，
    //   不中断整批（返回的 registered 只数真实存在的）。
    let mut missing: Vec<String> = Vec::new();
    for f in files {
        let name = std::path::Path::new(f)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| f.clone());
        if !std::path::Path::new(f).is_file() {
            missing.push(name.clone());
            logs.push(format!("  [准备] {name} —— 源文件已不存在，跳过"));
            continue;
        }
        logs.push(format!("  [准备] {name}"));
        registered += 1;
    }
    if !missing.is_empty() {
        logs.push(format!(
            "  [准备] {} 个文件的源文件找不到了（可能已删除或移动过），本次不处理它们",
            missing.len()
        ));
    }
    logs.push(format!("  [准备] {registered} 个文件已就绪"));

    Ok((registered, logs))
}

/// 分块复制，每块之后检查一次是否被取消。
///
/// 被取消时会把写到一半的目标文件删掉 —— 留个半截文件在 0pre 里
/// 会被下一步当成正常输入，处理出莫名其妙的结果。
#[allow(dead_code)]
fn copy_file_cancellable(
    src: &str,
    dst: &str,
    cancelled: &dyn Fn() -> bool,
) -> std::io::Result<()> {
    use std::io::{Read, Write};

    let mut reader = std::fs::File::open(src)?;
    let mut writer = std::fs::File::create(dst)?;

    // 4 MB 一块：够大（系统调用次数不至于太密），
    // 又够小（13 GB 也就 3300 次检查，取消的延迟感觉不出来）
    let mut buf = vec![0u8; 4 * 1024 * 1024];

    loop {
        if cancelled() {
            // 先把句柄放掉再删，否则 Windows 上文件还被占着删不掉
            drop(writer);
            let _ = std::fs::remove_file(dst);
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "复制被取消",
            ));
        }

        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
    }

    writer.flush()?;
    Ok(())
}

/// 这一行值不值得显示在界面的「当前动作」里。
///
/// 过滤掉三类噪音（都是实测里真的出现过、把界面搞乱的）：
///   · torch / python 的警告：`W1016 18:59:55.484000 31704 site-packages\tor...`
///   · 第三方库的日志：`2026-10-16 18:59:48,310 - INFO - separator - xxx`
///   · 只有盘符路径、没有说明的碎行
fn is_meaningful_line(line: &str) -> bool {
    let t = line.trim();
    if t.chars().count() < 2 {
        return false;
    }

    // 时间戳开头的库日志
    if t.starts_with("20") && t.matches(" - ").count() >= 2 {
        return false;
    }

    // torch / warnings 的级别前缀（W1016、E1016、I1016……）
    let head: String = t.chars().take(2).collect();
    if head == "W1" || head == "E1" || head == "I1" {
        return false;
    }

    // 栈帧 / 库路径
    if t.contains("site-packages") || t.contains("File \"") {
        return false;
    }

    // 光秃秃一个路径（第二个字符是冒号、且整行没有空格）
    let chars: Vec<char> = t.chars().collect();
    if chars.len() > 3 && chars[1] == ':' && !t.contains(' ') {
        return false;
    }

    true
}

/// 跑一个阶段。stage 从 1 开始。
///
/// 这个函数会被塞进 spawn_background，所以签名必须是
/// FnOnce(CancellationToken) -> 某个消息的形态；这里为了能被多次调用，
/// 做成一个接受 stage 的构造函数。
/// 各阶段"真的开始吃 GPU 了"的标志行。
///
/// ── 为什么不能用脚本自己的"开始处理"那几行 ──
///
///   第一版把标志设成脚本打印的
///       b → "开始批量处理目录 ..."
///       d → "开始推理: xxx"
///   结果踩了坑：脚本打完这行之后，还要过几十秒 GPU 才有动静。
///   用户截图反馈「显示已加载，但是显卡没干活呀」——
///   因为 separator.load_model() 只把权重读进【内存】，
///   ONNX Runtime 的推理会话是【惰性创建】的：真正第一次推理时才去
///   加载 CUDA provider、编译 kernel。这段时间 GPU 占用是 0%，
///   脚本却已经宣称"开始批量处理"了。
///
/// ── 现在用什么判断 ──
///
///   用 tqdm 进度条。separator / faster-whisper 真正开始推理时会输出
///      0%|          | 0/706 [00:00<?, ?it/s]
///   这行的 `it/s]` 尾巴是 tqdm 的固定格式，只有真在算才会出现。
///   它出现 = GPU 已经在干活，这时候说"已加载、正在处理"才准确。
///
///   c 阶段（pyannote VAD）没有 tqdm，保留它自己的标志。
pub fn ready_marker(mode: RunMode, stage: usize) -> &'static str {
    match mode {
        RunMode::Compat | RunMode::Cloud => match stage {
            2 => "处理:",
            3 => "翻译:",
            _ => "",
        },
        _ => match stage {
            2 => "处理音频:",
            3 => "it/s]",
            4 => "it/s]",
            _ => "",
        },
    }
}

pub fn run_stage(
    mode: RunMode,
    stage: usize,
    _token: CancellationToken,
    latest: Arc<Mutex<String>>,
    ready: Arc<std::sync::atomic::AtomicBool>,
    // tqdm 进度的独立通道（0.0~1.0）。和 latest 分开，避免互相覆盖。
    frac: Arc<Mutex<f64>>,
    // tqdm 自己算的剩余秒数（0 表示没有）。同样独立，避免和上面两个抢。
    eta: Arc<Mutex<f64>>,
    // 最后一条字幕的结束时间（秒，原始音频时间轴）。
    // 第4步用它算真实进度，见 ui 侧的 recompute_progress。
    sub_end: Arc<Mutex<f64>>,
    // ★ v1.30.3：设备测速结果（兼容模式第3步开跑前测）。
    //   由 worker 转成 UI 事件，界面据此弹窗问用户「要不要改用纯 CPU」。
    bench: Arc<Mutex<Option<(String, f64, f64, bool, String)>>>,
    // ★ v1.30.3：运行时状态行（模型 tok/s · CPU 占用 · 实时频率）。
    //   和 bench 分开：状态是持续刷新的，bench 是一次性的。
    stat: Arc<Mutex<String>>,
    // ★ v1.30.3：段进度（识别/翻译 已处理/总数 · 段每分 · 剩余分）。
    //   独立通道 —— 段进度每 20 段才一条，和每 0.3 秒一条的字幕行
    //   共用 latest 会被瞬间覆盖（实测就是这样丢的）。
    segs: Arc<Mutex<String>>,
) -> StageResult {
    let (_, script, _) = stages(mode)[stage - 1];
    let marker = ready_marker(mode, stage);

    // ★ v1.30.7：进入新的一步就清空段进度。
    //
    //   为什么必须清：`segs` 是跨 stage 共享的 Arc<Mutex<String>>。
    //   第 2 步（语音转写）跑完时最后一条是 tqdm 的 `100%|...| 1/1`，
    //   被 tqdm 解析块写成「分析 1/1 项（100%）」；紧接着第 3 步开跑，
    //   而第 3 步开跑前先要测速（`[测速] 正在比较纯 CPU 与核显的速度…`），
    //   测速期间没有任何 tqdm/segs 输出 —— 于是界面上「当前动作」一直
    //   挂着第 2 步的「分析 1/1 项（100%）」，总进度条也停在 33%
    //   不动，用户以为卡死（实测反馈 m20980）。
    //
    //   清成空串而不是 "处理中"：界面只在非空时画那一行，
    //   宁可这一两秒没有数字，也不要显示一个假的 100%。
    if let Ok(mut v) = segs.lock() {
        v.clear();
    }

    // ★ 把界面选的运行模式传给 Python（环境变量 ASMR_LITE）。
    //
    //   以前 Python 侧的 compute_type 只按【显存大小】决定（settings.py），
    //   12 GB 的卡永远 float16 —— 于是界面上选「精简模式」是个空操作，
    //   实测用户选了显存占用纹丝不动（11.4/12.0 GB）。
    //   现在用户手动选精简 = 明确要求省显存，settings.py 认这个变量，
    //   强制走 int8_float16（识别显存约 4.0 GB → 2.0 GB，慢约 20%）。
    //
    //   每个阶段开跑前都设一次，保证切换模式后立刻生效。
    backend::set_lite_mode(mode == RunMode::Lite);
    // ★ 纯 Rust 阶段（不 spawn Python）：v1.21 起字幕整理走这里。
    //   日志行直接产出，进度/ETA 不参与（整理只要几十毫秒）。
    if let Some(kind) = script.strip_prefix("rust:") {
        let lines = match kind {
            "tidy" => {
                let app_dir = std::path::Path::new(config::work_dir()).join("app");
                let asr_dir = config::dir_asr();
                srt::tidy_dir(std::path::Path::new(&asr_dir), &app_dir)
            }
            _ => vec![format!("[阶段] 未知的 Rust 阶段：{kind}")],
        };
        if let Some(last) = lines.last() {
            if let Ok(mut l) = latest.lock() {
                *l = last.clone();
            }
        }
        return StageResult {
            stage,
            code: 0,
            lines,
        };
    }
    let ready2 = Arc::clone(&ready);

    // on_line 是 Fn（不是 FnMut），用 Arc<Mutex<..>> 收集
    let sink: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink2 = Arc::clone(&sink);
    let latest2 = Arc::clone(&latest);
    let frac2 = Arc::clone(&frac);
    let eta2 = Arc::clone(&eta);
    let sub2 = Arc::clone(&sub_end);
    let bench2 = Arc::clone(&bench);
    let stat2 = Arc::clone(&stat);
    let segs2 = Arc::clone(&segs);

    let code = backend::run_script(
        &config::python_exe(),
        config::work_dir(),
        script,
        move |line| {
            // ★ 结构化事件（v1.17，协议见 app/events.py）：
            //   脚本用 "@@EV@@ " 前缀输出机器可读行。
            //   这里【只更新与下面正则完全相同的变量】（sub_end），
            //   不引入新的进度/ETA 算法 —— 事件只是同一份数据更可靠的
            //   来源，正则继续兜底。事件行不进日志、不当"当前动作"。
            if let Some(ev) = line.strip_prefix("@@EV@@ ") {
                // 7 段 = kind + 最多 6 个字段。bench 有 6 个字段（advice 可能
                // 含 '|'，放最后一段就不会被切碎），segs 只用到前 5 个。
                let mut parts = ev.splitn(7, '|');
                let kind = parts.next().unwrap_or("");
                if kind == "sub" {
                    let _start = parts.next();
                    if let Some(end_s) = parts.next() {
                        if let Ok(end) = end_s.trim().parse::<f64>() {
                            if end > 0.0 {
                                if let Ok(mut v) = sub2.lock() {
                                    *v = end;
                                }
                            }
                        }
                    }
                    return;
                }
                if kind == "check" {
                    // ★ v1.40.9：复核字幕进度 check|done|total|phase
                    //
                    //   第 4 步 whisper 解码完之后还有一段活儿：拿 Haas-ja 把
                    //   可疑段再听一遍（1147 秒素材约 35 秒，2.1 小时素材约
                    //   2 分钟）。这段时间 tqdm 已经满格、进程还没退，界面
                    //   一格数字不动 —— 用户以为卡死（实测 m28054）。
                    //
                    //   和其它用户说明：其它用户不知道这里在调另一个识别
                    //   引擎复核，所以文案必须自己讲清楚「在复核已产生的字幕」。
                    //   和兼容模式第 2 步（Haas 转写）的进度观感保持一致：
                    //   同样是「第 k/N 段 · 已用时间」，只是活儿的名字不同。
                    let d = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
                    let t = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
                    let ph = parts.next().unwrap_or("").trim().to_string();
                    if let (Some(d), Some(t)) = (d, t) {
                        let txt = if ph == "start" {
                            format!("开始复核已产生的字幕（共 {t} 条）…")
                        } else if ph == "done" {
                            format!("复核完成：{t} 条字幕已整理")
                        } else {
                            let pct = d as f64 / t.max(1) as f64 * 100.0;
                            format!("复核字幕：第 {d}/{t} 条（{pct:.0}%）")
                        };
                        if let Ok(mut v) = segs2.lock() {
                            *v = txt;
                        }
                    }
                    return;
                }
                if kind == "segs" {
                    // ★ v1.30.3：段进度 segs|done|total|段每分|剩余分
                    //   ★ 必须走【独立通道】—— 段进度每 20 段才输出一条，
                    //   而字幕行动辄每 0.3 秒一条，共用 latest 会被瞬间覆盖，
                    //   界面上根本看不到（实测就是这样丢的）。
                    let done = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
                    let total = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
                    let spm = parts.next().and_then(|s| s.trim().parse::<f64>().ok());
                    let left = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
                    if let (Some(d), Some(t)) = (done, total) {
                        // ★ v1.40.9：这行文案重写，原来的「处理 7150/7168 段
                        //   （100%）· 518.1 段/分 · 剩约 0 分」有两处会误导：
                        //
                        //   ① 名词是「处理 N/M 段」，用户不知道段是什么、
                        //      也不知道是第几步在数段（实测 m28054 反馈
                        //      「output 的描述不直观，看不懂在干嘛」）。
                        //      现在按阶段说人话：识别/分离/翻译 + 单位说明。
                        //   ② 「剩约 0 分」最坏 —— 段数剩得少时它恒为 0，
                        //      而实际后面还有整段收尾（人声复核、合并、写盘、
                        //      改名），数字停在 0 分不动，看着像卡死。
                        //      现在剩不到 1 分钟就说「即将完成」，并且点明
                        //      这只是【本步】的剩余。
                        let _pct = d as f64 / t.max(1) as f64 * 100.0;
                        let _what = match stage {
                            2 => "识别字幕",
                            3 => "翻译字幕",
                            4 => "语音识别",
                            _ => "处理",
                        };
                        let _unit = if stage == 2 || stage == 4 { "段语音" } else { "句字幕" };
                        let _tail = match left.unwrap_or(0) {
                            0 => "即将完成本步".to_string(),
                            n if n == 1 => "本步剩约 1 分钟".to_string(),
                            n => format!("本步剩约 {n} 分钟"),
                        };
                        let txt = format!(
                            "{_what}：第 {d}/{t} {_unit}（{_pct:.0}%）· {:.1} {_unit}/分 · {_tail}",
                            spm.unwrap_or(0.0)
                        );
                        if let Ok(mut v) = segs2.lock() {
                            *v = txt;
                        }
                    }
                    return;
                }
                if kind == "stat" {
                    // ★ v1.30.3：运行时状态 stat|<整行文本>
                    //   模型 tok/s + CPU 占用 + 实时频率，由 status_probe
                    //   采集后直接给一行成品文字，界面显示在「当前动作」下。
                    let txt = parts.next().unwrap_or("").to_string();
                    if !txt.is_empty() {
                        if let Ok(mut v) = stat2.lock() {
                            *v = txt;
                        }
                    }
                    return;
                }
                if kind == "bench" {
                    // ★ v1.30.3：设备测速结果 bench|prefer|cpu_ms|vk_ms|need|advice
                    //   写进共享槽，由 worker 转成 UI 事件（弹窗询问用户）。
                    let prefer = parts.next().unwrap_or("").to_string();
                    let cpu_ms = parts.next().and_then(|s| s.trim().parse::<f64>().ok())
                        .unwrap_or(0.0);
                    let vk_ms = parts.next().and_then(|s| s.trim().parse::<f64>().ok())
                        .unwrap_or(0.0);
                    let need = parts.next().map(|s| s.trim() == "1").unwrap_or(false);
                    let advice = parts.next().unwrap_or("").to_string();
                    if let Ok(mut b) = bench2.lock() {
                        *b = Some((prefer, cpu_ms, vk_ms, need, advice));
                    }
                    return;
                }
                // 其它事件（progress 等）暂不处理
                return;
            }

            // ★ 字幕时间戳的解析【刻意放在 is_meaningful_line 外面】。
            //
            //   字幕行 [6347.13s -> 6358.25s]: 好高兴 是第4步进度的
            //   唯一数据源。那个时间戳就是【原始音频时间轴】
            //   （分离结果被填回了原长度），所以"最后一条字幕到哪"
            //   就等于"处理到音频的第几秒"。
            //
            //   放在过滤外面是为了防止将来 is_meaningful_line 加了新规则
            //   把字幕行误判掉 —— 那样进度会永远到不了 100%，
            //   而且不会有任何报错，属于最难查的静默失效。
            if let Some(c) = config::translation_re().captures(line) {
                if let Ok(end) = c[2].trim().parse::<f64>() {
                    if end > 0.0 {
                        if let Ok(mut v) = sub2.lock() {
                            *v = end;
                        }
                    }
                }
            }

            // 顺手把"最新一行"也记下来。
            //
            // 界面用 Msg::Tick（每秒一次）去读它，于是脚本正在干什么
            // （"正在加载模型"、"提取中: xxx"、whisper 的进片段进度）
            // 能实时显示在进度卡片上 —— 不用等整个阶段跑完。
            //
            // ★ 但只记【有信息量】的行。脚本的原始输出里混着大量噪音：
            //   torch 的 W1016 警告、第三方库的 INFO 日志、纯路径行。
            //   照单全收的话，「当前动作」那栏显示的就是一串看不懂的东西
            //   （实测出现过 `W1016 18:59:55.484000 31704 site-packages\tor...`）。
            // 模型加载完成的标志行 —— 置位之后界面会把提示改成
            // 「模型已加载」。见 ready_marker()。
            if !marker.is_empty() && line.contains(marker) {
                ready2.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            if is_meaningful_line(line) {
                // ★ tqdm 进度行要【优先保留】，不能被「[等待]」心跳行挤掉。
                //
                //   第3步分离期间，两路输出交替刷新：
                //     · tqdm 每 0.45 秒一行：  3%|▎  | 5/173 [00:02<01:23, 2.02it/s]
                //     · 心跳每 3 秒一行：      [等待] 人声分离 xxx 已用 3 秒 ...
                //
                //   原来是谁最后写谁生效，于是 live_line 大部分时间停在
                //   「[等待]」上。界面每 100ms 去读一次，几乎总会读到心跳行，
                //   解析不到 tqdm → stage_frac 一直是 0 → 进度条钉在 14% 不动，
                //   直到第3步跑完才跳到 50%（实测用户反馈"突然从14到50"）。
                //
                //   规则改成：
                //     · tqdm 行 → 总是覆盖
                //     · 非 tqdm 行 → 只在当前不是 tqdm 行时才覆盖
                //   （阶段跑完后 live_line 会停在 100% 那行，但那时
                //     StageDone 已经把 stage_frac 置 1.0，不影响。）
                // ★ live_line 恢复成单纯的"最新一行"。
                //
                //   曾经为了修「进度条不动」让它优先保留 tqdm 行，结果
                //   字幕行（非 tqdm）被条件排除、根本写不进去 ——
                //   实时预览整段空白，直到这一步跑完才一次性冒出来。
                //
                //   现在进度改用独立通道 live_frac（下面几行），
                //   live_line 只负责给「当前动作」和「实时预览」用。
                if let Ok(mut l) = latest2.lock() {
                    *l = line.to_string();
                }

                // ★ 独立通道：把 tqdm 进度写进 live_frac。
                //
                //   为什么必须分开：第4步识别期间，tqdm 每 3 秒一行，
                //   字幕行每 0.3 秒一条，两者共用 live_line 必然互相覆盖 ——
                //   界面 100ms 轮询时，要么读到字幕（丢进度），
                //   要么读到 tqdm（丢字幕）。实测两种症状都出现过。
                if let Some(c) = config::tqdm_re().captures(line) {
                    let cur: f64 = c[1].parse().unwrap_or(0.0);
                    let tot: f64 = c[2].parse().unwrap_or(0.0);
                    if tot > 0.0 {
                        if let Ok(mut f) = frac2.lock() {
                            *f = (cur / tot).clamp(0.0, 1.0);
                        }
                        // ★ v1.30.7：第 2/3 步也上报「段进度」。
                        //
                        //   原来只有第 4 步（识别）和兼容模式第 2/3 步会发
                        //   `@@EV@@ segs|...`，全量模式跑第 2 步 VAD / 第 3 步
                        //   分离时「进度」卡片只有「当前阶段 · 已用时间」，
                        //   没有任何数字，用户以为卡住了（实测反馈）。
                        //
                        //   这两步本来就有 tqdm（第 3 步的 "it/s]" 就是
                        //   ready_marker 用来判活的），直接在解析 tqdm 的
                        //   地方顺手写进 segs 通道即可，不用改 Python。
                        if stage == 2 || stage == 3 {
                            // ★ v1.40.9：这里原来只写「分析 3/17 项（18%）」，
                            //   「项」是什么、这一步在干什么都没说（m28054）。
                            //   补上这一步的实际动作和单位。
                            let pct = (cur / tot) * 100.0;
                            let txt = if stage == 2 {
                                format!("人声检测：第 {cur:.0}/{tot} 个片段（{pct:.0}%）")
                            } else {
                                format!("人声分离：第 {cur:.0}/{tot} 个片段（{pct:.0}%）")
                            };
                            if let Ok(mut v) = segs2.lock() {
                                *v = txt;
                            }
                        }
                    }
                }

                // ★ 顺手把 tqdm 自己算的剩余时间也抓下来。
                //
                //   tqdm 行里有 [00:01<01:12, 18.53seconds/s]，
                //   尖括号后面就是它算的剩余。这是【按真实处理速度】
                //   实时更新出来的，比我们拿成本模型估准得多 ——
                //   而且从第一帧就有了。
                if let Some(c) = config::tqdm_eta_re().captures(line) {
                    if let Some(rem) = config::parse_hms(&c[2]) {
                        if let Ok(mut r) = eta2.lock() {
                            // 注意：rem 可以是 0（tqdm 说"没剩了"），
                            // 这和"还没拿到 ETA"是两回事。
                            // 用 -1 表示后者，见 ui 侧的初始化。
                            *r = rem;
                        }
                    }
                }
            }
            if let Ok(mut v) = sink2.lock() {
                v.push(line.to_string());
            }
        },
    )
    .unwrap_or(-1);

    let lines = match Arc::try_unwrap(sink) {
        Ok(m) => m.into_inner().unwrap_or_default(),
        Err(e) => e.lock().map(|v| v.clone()).unwrap_or_default(),
    };

    StageResult { stage, code, lines }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 在临时目录下造一个测试场景，返回 (工作根, srt 目录, 视频目录)
    fn make_scene(name: &str) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("asmr_test_{name}"));
        let _ = std::fs::remove_dir_all(&root);
        let srt = root.join("3asr");
        let vid = root.join("videos");
        std::fs::create_dir_all(&srt).unwrap();
        std::fs::create_dir_all(&vid).unwrap();
        (root, srt, vid)
    }

    // 核心行为：3asr\ 里带 _中文字幕 / _(Vocals) 后缀的文件，
    // 都要剥掉后缀、改成 .chs.srt，然后按勾选决定去向。
    //
    // .chs.srt 这个扩展名是关键：PotPlayer 靠语言代码识别外挂字幕，
    // 叫 xxx_中文字幕.srt 它不认，不会自动加载 —— 这是真实踩过的坑。
    #[test]
    fn strip_suffix_and_move_to_video_dir() {
        let (root, srt, vid) = make_scene("move");

        std::fs::write(srt.join("第一集_中文字幕.srt"), "字幕内容").unwrap();
        std::fs::write(srt.join("第二集_(Vocals)_model_x.srt"), "字幕内容").unwrap();
        std::fs::write(srt.join("孤儿.srt"), "没有对应视频").unwrap();

        let files = vec![
            vid.join("第一集.mp4").to_string_lossy().to_string(),
            vid.join("第二集.mkv").to_string_lossy().to_string(),
        ];

        let logs = finalize_subtitles_in(&srt.to_string_lossy(), &srt.to_string_lossy(), &files, true);

        assert!(vid.join("第一集.chs.srt").is_file(), "第一集应移到视频目录并改名");
        assert!(vid.join("第二集.chs.srt").is_file(), "第二集应移到视频目录并改名");
        assert!(!srt.join("第一集_中文字幕.srt").exists(), "原文件应已移走");
        assert!(srt.join("孤儿.chs.srt").is_file(), "孤儿字幕应放进输出目录并改名");

        let joined = logs.join("\n");
        assert!(joined.contains("移到视频旁 2 个"), "日志应统计出 2 个: {joined}");
        assert!(joined.contains("放进输出目录"), "日志应有放进输出目录的计数: {joined}");

        let _ = std::fs::remove_dir_all(&root);
    }

    // 不勾选时，有对应视频的字幕也应该【留在 3asr\】，
    // 但仍然要改名成 .chs.srt（否则播放器还是不认识）。
    #[test]
    fn keep_in_place_but_still_rename() {
        let (root, srt, vid) = make_scene("keep");

        std::fs::write(srt.join("第三集_中文字幕.srt"), "字幕内容").unwrap();
        let files = vec![vid.join("第三集.mp4").to_string_lossy().to_string()];

        finalize_subtitles_in(&srt.to_string_lossy(), &srt.to_string_lossy(), &files, false);

        assert!(srt.join("第三集.chs.srt").is_file(), "应留在 3asr 并改名");
        assert!(!vid.join("第三集.chs.srt").exists(), "不该跑到视频目录去");

        let _ = std::fs::remove_dir_all(&root);
    }

    // 幂等：已经叫 .chs.srt 的字幕，再来一轮不能再叠一层 .chs。
    //
    //   历史上这里少了剥 .chs 的一步，加上「字幕留在 3asr」时源目录就是
    //   目标目录，于是每跑一轮多一级 .chs —— 实测滚到 252 个字符、撞上
    //   MAX_PATH，之后每轮整理都报 os error 123，还顺带把同一轮真正的
    //   字幕一并拖下水（35 次「失败 1 个」）。
    #[test]
    fn chs_suffix_is_idempotent() {
        let (root, srt, vid) = make_scene("idempotent");

        std::fs::write(srt.join("bgm_test.chs.srt"), "字幕内容").unwrap();
        let files: Vec<String> = Vec::new(); // 没有对应视频

        let logs =
            finalize_subtitles_in(&srt.to_string_lossy(), &srt.to_string_lossy(), &files, false);

        assert!(
            srt.join("bgm_test.chs.srt").is_file(),
            "应保持原名，不能变成 .chs.chs.srt；日志: {logs:?}"
        );
        assert!(
            !srt.join("bgm_test.chs.chs.srt").exists(),
            "不能叠加 .chs 后缀"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    // 目标文件已存在时必须能覆盖 —— Windows 的 rename 不会自动覆盖，
    // 不先删掉就会失败，然后字幕就丢在原地了。
    #[test]
    fn overwrite_existing_target() {
        let (root, srt, vid) = make_scene("overwrite");

        std::fs::write(srt.join("第四集_中文字幕.srt"), "新字幕").unwrap();
        std::fs::write(vid.join("第四集.chs.srt"), "旧字幕").unwrap();

        let files = vec![vid.join("第四集.mp4").to_string_lossy().to_string()];
        // 源 = srt（字幕生成的地方），目标 = 视频所在目录（copy_to_video=true 时会用它）
        finalize_subtitles_in(&srt.to_string_lossy(), &vid.to_string_lossy(), &files, true);

        let content = std::fs::read_to_string(vid.join("第四集.chs.srt")).unwrap();
        assert_eq!(content, "新字幕", "旧文件应被新字幕覆盖");

        let _ = std::fs::remove_dir_all(&root);
    }

    // 日文字幕（兼容模式勾了「额外生成日文字幕」）必须保住 `.jpn` 语言代码：
    //   播放器靠它把两份字幕认成「同一部片的两种语言」。
    //   不认的话会被改成 `xxx.jpn.chs.srt` —— 播放器再也认不出这是日文字幕。
    #[test]
    fn jpn_suffix_is_kept() {
        let (root, srt, vid) = make_scene("jpn");

        std::fs::write(srt.join("第一集.jpn.srt"), "日本語の字幕").unwrap();
        let files = vec![vid.join("第一集.mp4").to_string_lossy().to_string()];

        let logs =
            finalize_subtitles_in(&srt.to_string_lossy(), &vid.to_string_lossy(), &files, true);

        assert!(
            vid.join("第一集.jpn.srt").is_file(),
            "日文字幕应改名成 <视频名>.jpn.srt；日志: {logs:?}"
        );
        assert!(
            !vid.join("第一集.jpn.chs.srt").exists(),
            "不能把 .jpn 又拼上 .chs"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    // 目录不存在时不能 panic，返回一条提示就行
    #[test]
    fn missing_dir_does_not_panic() {
        let logs = finalize_subtitles_in(
            r"Z:\definitely\not\here",
            r"Z:\definitely\not\here",
            &[],
            true,
        );
        assert!(logs[0].contains("找不到目录"), "应给出提示: {logs:?}");
    }

    // ── 【产物兜底】的判据 ──────────────────────────────────────────
    //
    // 第 4 步跑完、字幕已经写完，进程却在退出时崩掉（实测 0xC0000409）。
    // 这时按失败处理会让用户白等十几分钟，还拿不到已经做好的字幕，
    // 所以 worker.rs 会先看 3asr\ 里有没有【本次新产出】的字幕。
    // 判据只有一条：mtime >= 本文件开始处理的时刻。
    //
    // 这条判据最容易错的地方，是把上一轮的残留当成新产物 ——
    // 那样真正的失败会被判成成功，用户拿到旧字幕却毫不知情。

    #[test]
    fn new_subtitle_after_start_is_detected() {
        let (root, srt, vid) = make_scene("fallback_new");
        std::fs::write(
            srt.join("第五集.chs.srt"),
            "这是本次刚写出来的字幕，长度远超三十二字节的阈值。",
        )
        .unwrap();
        let since = std::time::SystemTime::now() - std::time::Duration::from_secs(5);
        let file = vid.join("第五集.mp4").to_string_lossy().to_string();
        assert!(
            has_any_subtitle_for_in(&srt.to_string_lossy(), &file, since),
            "本次新产出的字幕应被认出来"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_subtitle_from_previous_run_is_ignored() {
        let (root, srt, vid) = make_scene("fallback_old");
        std::fs::write(
            srt.join("第六集.chs.srt"),
            "这是上一轮残留的字幕，长度同样远超三十二字节。",
        )
        .unwrap();
        // since 放到未来 → 文件必然更旧，必须判成「不是本次产物」
        let since = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let file = vid.join("第六集.mp4").to_string_lossy().to_string();
        assert!(
            !has_any_subtitle_for_in(&srt.to_string_lossy(), &file, since),
            "上一轮残留不能当成本次产物，否则真失败会被误判成成功"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_and_prefix_sibling_srt_are_ignored() {
        let (root, srt, vid) = make_scene("fallback_edge");
        // 空壳文件：写到一半就崩，内容不足 32 字节 → 不认
        std::fs::write(srt.join("第七集.chs.srt"), "短").unwrap();
        // 前缀相同但其实是另一个视频的字幕 → 不认
        std::fs::write(
            srt.join("第七集2.chs.srt"),
            "这是另一个视频的字幕，前缀相同但不是同一个文件。",
        )
        .unwrap();
        let since = std::time::SystemTime::now() - std::time::Duration::from_secs(5);
        let file = vid.join("第七集.mp4").to_string_lossy().to_string();
        assert!(
            !has_any_subtitle_for_in(&srt.to_string_lossy(), &file, since),
            "空壳文件和前缀相同的兄弟文件都不能误判"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    // 「仅 ASS」：产物只有 .ass，且 3asr 里那份 srt 要被清掉 ——
    // 留着它下一轮收尾又会把它当输入重转一遍，用户也会看到两份文件。
    #[test]
    fn ass_only_outputs_ass_and_drops_srt() {
        let (root, srt, vid) = make_scene("ass_only");
        std::fs::write(
            srt.join("第八集_中文字幕.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nお姉さん\n姐姐\n",
        )
        .unwrap();
        let files = vec![vid.join("第八集.mp4").to_string_lossy().to_string()];

        let logs = finalize_subtitles_fmt(
            &srt.to_string_lossy(),
            &srt.to_string_lossy(),
            &files,
            true,
            crate::srt::SubFmt::Ass,
            false,
        );

        let ass = vid.join("第八集.chs.ass");
        assert!(ass.is_file(), "应生成 .chs.ass；日志: {logs:?}");
        assert!(!vid.join("第八集.chs.srt").exists(), "仅 ASS 时不该留 srt");
        assert!(!srt.join("第八集_中文字幕.srt").exists(), "源 srt 应被清掉");

        let t = std::fs::read_to_string(&ass).unwrap();
        assert!(t.contains("Style: Default,SimHei,52"), "样式没写进 ASS：{t}");
        assert!(t.contains("\\N姐姐"), "双语两行应转成 \\N：{t}");

        let _ = std::fs::remove_dir_all(&root);
    }

    // 「两个都要」：同名 .chs.srt + .chs.ass 并存
    // （播放器优先加载 ASS，SRT 留作备份 / 给不认 ASS 的软件）。
    #[test]
    fn both_formats_written() {
        let (root, srt, vid) = make_scene("both_fmt");
        std::fs::write(
            srt.join("第九集_中文字幕.srt"),
            "1\n00:00:01,000 --> 00:00:02,000\nこんばんは\n晚上好\n",
        )
        .unwrap();
        let files = vec![vid.join("第九集.mp4").to_string_lossy().to_string()];

        finalize_subtitles_fmt(
            &srt.to_string_lossy(),
            &vid.to_string_lossy(),
            &files,
            true,
            crate::srt::SubFmt::Both,
            false,
        );

        assert!(vid.join("第九集.chs.srt").is_file(), "SRT 也要在");
        assert!(vid.join("第九集.chs.ass").is_file(), "ASS 也要在");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// ★ v1.29：用户问的正是这个组合 ——「字幕放视频旁」+「软字幕」同时勾选。
    ///
    /// 预期行为（必须实测确认，不能靠读代码推断）：
    ///   视频旁边同时出现：
    ///     ① 测试片.chs.srt   ← 外挂字幕，播放器可自动加载
    ///     ② 测试片（软字幕）.mp4 ← 内嵌字幕轨的视频副本
    ///   原视频不动。
    #[test]
    #[ignore]
    fn sidecar_and_embedded_coexist() {
        let root = std::env::temp_dir().join("asmr_sidecar_embed");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("vid")).unwrap();
        std::fs::create_dir_all(root.join("3asr")).unwrap();

        let Some(ff) = crate::softsub::ffmpeg_exe() else {
            eprintln!("没有 ffmpeg，跳过");
            return;
        };
        let vid = root.join("vid").join("测试片.mp4");
        let st = std::process::Command::new(&ff)
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(["-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=3"])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=3"])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
            .arg(&vid)
            .status()
            .unwrap();
        assert!(st.success());

        std::fs::write(
            root.join("3asr").join("测试片_中文字幕.srt"),
            "1\n00:00:00,500 --> 00:00:02,500\n外挂字幕内容\n",
        )
        .unwrap();

        let logs = finalize_subtitles_fmt(
            &root.join("3asr").to_string_lossy(),
            &root.join("vid").to_string_lossy(),
            &[vid.to_string_lossy().to_string()],
            true,  // ★ 字幕直接放到视频旁边
            crate::srt::SubFmt::Srt,
            true,  // ★ 同时勾选软字幕
        );
        for l in &logs {
            eprintln!("{l}");
        }

        let sidecar = root.join("vid").join("测试片.chs.srt");
        let embedded = root.join("vid").join("测试片（软字幕）.mp4");

        assert!(sidecar.is_file(), "没生成外挂字幕: {logs:?}");
        assert!(embedded.is_file(), "没生成软字幕视频: {logs:?}");
        assert!(vid.is_file(), "原视频被删了");

        // 外挂字幕内容正确
        let txt = std::fs::read_to_string(&sidecar).unwrap();
        assert!(txt.contains("外挂字幕内容"));

        // 内嵌的确实带字幕流
        let probe = std::process::Command::new(&ff)
            .args(["-hide_banner", "-i"])
            .arg(&embedded)
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&probe.stderr).contains("Subtitle:"),
            "软字幕视频里没有字幕流"
        );

        // 目录里应该正好这两份产物 + 原视频
        eprintln!("\n=== 视频目录内容 ===");
        if let Ok(rd) = std::fs::read_dir(root.join("vid")) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                let sz = e.metadata().map(|m| m.len()).unwrap_or(0);
                eprintln!("  {n}  ({sz} bytes)");
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    /// 端到端：finalize + 软字幕封装（真实 ffmpeg、真实视频文件）。
    ///
    /// 默认 `#[ignore]`：普通 cargo test 不该依赖 ffmpeg 和真实素材。
    /// 手工跑：cargo test --release -- --ignored finalize_then_embed_soft
    #[test]
    #[ignore]
    fn finalize_then_embed_soft() {
        let root = std::env::temp_dir().join("asmr_e2e_soft");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("videos")).unwrap();
        std::fs::create_dir_all(root.join("3asr")).unwrap();

        // 造一个 3 秒视频
        let Some(ff) = crate::softsub::ffmpeg_exe() else {
            eprintln!("没有 ffmpeg，跳过");
            return;
        };
        let vid = root.join("videos").join("测试片.mp4");
        let st = std::process::Command::new(&ff)
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(["-f", "lavfi", "-i", "testsrc=size=640x360:rate=15:duration=3"])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=3"])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
            .arg(&vid)
            .status()
            .unwrap();
        assert!(st.success(), "造视频失败");

        // 3asr 里放一份脚本产出的字幕（命名要符合收尾约定）
        std::fs::write(
            root.join("3asr").join("测试片_中文字幕.srt"),
            "1\n00:00:00,500 --> 00:00:02,500\n第一句字幕\n",
        )
        .unwrap();

        let files = vec![vid.to_string_lossy().to_string()];
        // 用带显式源/目标目录的版本 —— 顶层 finalize_subtitles_opt 会把源目录
        // 写死成 config::dir_asr()（真实的 3asr），测试必须能指定临时目录。
        let logs = finalize_subtitles_fmt(
            &root.join("3asr").to_string_lossy(),
            &root.join("videos").to_string_lossy(),
            &files,
            true, // 放视频旁边
            crate::srt::SubFmt::Srt,
            true, // ★ 开启软字幕封装
        );
        for l in &logs {
            eprintln!("{l}");
        }

        // ① 字幕搬到了视频旁边
        let moved_srt = root.join("videos").join("测试片.chs.srt");
        assert!(moved_srt.is_file(), "字幕没搬到视频旁: {logs:?}");

        // ② 生成了带字幕流的视频副本
        let soft = root.join("videos").join("测试片（软字幕）.mp4");
        assert!(soft.is_file(), "没生成软字幕视频: {logs:?}");

        // ③ 原视频必须还在且大小未变（embed 不能覆盖原文件）
        assert!(vid.is_file(), "原视频被删了！");

        let out_len = std::fs::metadata(&soft).unwrap().len();
        let src_len = std::fs::metadata(&vid).unwrap().len();
        eprintln!("原视频 {src_len} bytes，软字幕版 {out_len} bytes");
        assert!(out_len > 0);

        // ④ 日志里要说清楚封装成功
        assert!(
            logs.iter().any(|l| l.contains("已封装")),
            "日志里没有封装成功记录: {logs:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}

/// 彻底删除所有中间过程文件，只保留字幕。返回 (删掉个数, 失败个数)。
///
/// 清理范围（按流程顺序）：
///     0pre\    —— 用户音视频的副本
///     1audio\  —— 人声分离出的 WAV（可能有几百 MB）
///     2vad\    —— VAD 切出来的片段 srt
/// 保留：
///     3asr\    —— 最终字幕，绝对不碰
///
/// ★ 用 std::fs::remove_file —— 这是【永久删除】：不进回收站、无法撤销。
///   这是用户明确要求的行为：字幕一生成完就全删干净，中途点停止也立刻删，
///   不弹窗问、也不留残骸。
///
/// ⚠️ 刚杀过子进程时文件句柄可能还没释放，所以失败要重试几轮。
///    Python 版是重试 4 次、每次 sleep 0.3s，这里保持一致。
///
/// ⚠️ 只删文件，不删目录本身 —— 四个脚本都假定这些目录存在。
///
/// `include_pre` 控制要不要连 0pre\ 一起清：
///    · 用户选了文件 → 清（马上会重新放新的进去）
///    · 用户没选文件、要靠 0pre\ 里现成的东西跑 → 【不清】，
///      否则就把他手动放进去的文件删掉了，反而没东西可处理。
pub fn purge_process_files(include_pre: bool) -> (usize, usize) {
    let mut deleted = 0usize;
    let mut failed = 0usize;

    let mut dirs: Vec<String> = vec![config::dir_audio(), config::dir_vad()];
    if include_pre {
        dirs.insert(0, config::dir_pre());
    }

    // 源文件清单（_input.txt）也要清掉。
    // 它是 prepare 阶段写在【工作目录根】的那份路径列表，
    // 留着的话下次 a_提取音频.py 会读到过期内容。
    if include_pre {
        let list_path = format!(r"{}\_input.txt", config::data_dir());
        if std::fs::remove_file(&list_path).is_ok() {
            deleted += 1;
        }
    }

    for d in dirs {
        if !std::path::Path::new(&d).is_dir() {
            continue;
        }

        let mut last_round_failed = 0usize;
        for attempt in 0..4u32 {
            let files: Vec<std::path::PathBuf> = match std::fs::read_dir(&d) {
                Ok(rd) => rd
                    .flatten()
                    .filter(|e| e.path().is_file())
                    .map(|e| e.path())
                    .collect(),
                Err(_) => break,
            };
            if files.is_empty() {
                break;
            }

            // 每轮重新算，最后只用最后一轮的结果报告失败数 ——
            // 不用累加，否则同一个文件在第一轮失败、第二轮成功会被记两次。
            let mut round_failed = 0usize;
            for f in &files {
                match std::fs::remove_file(f) {
                    Ok(_) => deleted += 1,
                    Err(_) => round_failed += 1,
                }
            }
            last_round_failed = round_failed;

            if round_failed == 0 || attempt == 3 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
        }
        failed += last_round_failed;
    }

    (deleted, failed)
}
