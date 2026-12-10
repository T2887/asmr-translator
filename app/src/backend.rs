// backend.rs —— 调用 Python 脚本并【实时】读取它的输出
//
// 为什么要写这么细，而不是直接用 BufReader::read_line：
//
//   1. 那些脚本输出的是 **GBK**（Windows 中文 cmd 的默认编码）。
//      BufReader::read_line 要求输入是合法 UTF-8，碰到中文会直接返回
//      InvalidData 错误 —— 结果是「一行中文都读不到」，但不报错、不崩，
//      只是日志区一片空白。所以必须【读原始字节】再自己按 \n 切。
//
//   2. stdout 和 stderr 必须【各开一个线程】读。只读一路的话，另一路的
//      管道缓冲区写满时，子进程会阻塞在 write 上永远不退出 —— 经典死锁。
//
//   3. on_line 是 Fn，两个线程都要用，所以包一层 Arc。

use std::io::{BufRead, BufReader, Read};
use std::os::windows::process::CommandExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

/// 一次性跑一小段 Python 代码，返回它 stdout（去掉首尾空白）。
///
/// 和 run_script 的区别：这个是【同步、短命】的，只为拿一个返回值，
/// 不需要逐行回调、也不需要能强杀。用来做设备检测这类一次性查询。
///
/// 编码处理和 run_script 一致：强制子进程 UTF-8 输出，这边按 UTF-8 解，
/// 不赌系统 locale。
pub fn run_python_inline(python_exe: &str, code: &str) -> Result<String, String> {
    let mut cmd = Command::new(python_exe);
    cmd.arg("-c")
        .arg(code)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("启动 {python_exe} 失败: {e}"))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("退出码 {:?}", out.status.code())
        } else {
            err
        });
    }

    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// CREATE_NO_WINDOW：不给子进程建控制台窗口。
/// 不加这个，每次跑脚本都会弹一个黑框出来。
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// 当前正在跑的子进程 PID。用于「停止」时强杀。
///
/// 为什么搞个全局变量：run_script 是阻塞执行的（在 spawn_background 的闭包里），
/// 外界拿不到那个 Child 的所有权。但要杀进程只需要 PID —— 有 PID 就能
/// 调 taskkill。这比把 Child 塞进 Arc<Mutex<>> 再和读管道线程抢所有权简单得多。
static CURRENT_PID: std::sync::Mutex<Option<u32>> = std::sync::Mutex::new(None);

/// 「精简模式」开关。
///
/// 背景：Python 侧的 compute_type（float16 / int8_float16）原本只由
/// settings.py 按【显存大小】决定 —— 12 GB 的卡永远走 float16，
/// 于是界面上选「精简模式」是个空操作（实测用户选了显存占用纹丝不动）。
/// 现在把界面选的模式通过环境变量 ASMR_LITE 传进去，settings.py 认它。
///
/// 为什么用环境变量而不是命令行参数：compute_type 是 settings.py 在
/// 【模块导入时】定的，那些脚本根本不接收参数；环境变量是唯一不用改
/// 脚本调用约定的注入点。
///
/// 用 AtomicBool 而不是普通 static：run_stage 在后台线程里设置它，
/// 而 run_script 也在（另一个）后台线程里读。虽然没有并发写，
/// 但跨线程共享可变状态必须用原子类型，否则是未定义行为。
static LITE_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 设置精简模式（true = 让 Python 强制走 int8 量化）。
/// 每次开跑一个阶段前由 `pipeline::run_stage` 设置，子进程继承。
pub fn set_lite_mode(on: bool) {
    LITE_MODE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// ★ v1.30.3：强制翻译走纯 CPU（测速后用户选择切换时置位）。
///
/// 背景：1.8B 小模型在核显上反而更慢（实测 1388ms vs 2752ms）。
/// 界面测速后弹窗询问，用户点「换成纯 CPU」→ 置位 → 传给
/// light_translate.py 的 ASMR_FORCE_DEVICE=cpu，它会跳过 Vulkan
/// 直接用 --device none。
static FORCE_CPU: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn set_force_cpu(on: bool) {
    FORCE_CPU.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn force_cpu() -> bool {
    FORCE_CPU.load(std::sync::atomic::Ordering::Relaxed)
}

/// 「额外生成日文字幕」开关（只对兼容模式有意义）。
///
/// 打开后兼容模式的第 3 步（light_translate.py）会带上日文原文：
///   · 关着 JPN_SEPARATE → 写进中文那一份里，一条字幕两行（日文在上、中文在下）
///   · 开着 JPN_SEPARATE → 额外再写一份纯日文的 `<名字>.jpn.srt`
///
/// 日文原文就是 SenseVoice 识别出、本来就要送进翻译的那段文本，所以
/// 打开它对速度【没有任何影响】（全量/精简模式没有日文原文可用，
/// 界面会把开关禁掉）。
static JPN_SUB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 「日文单独成文件」子开关（只在 JPN_SUB 打开时有意义）。
///
/// 关着（默认）：日文原文并进中文那份 `<名字>.chs.srt`，一条字幕两行。
/// 开着：中文归中文，日文额外写 `<名字>.jpn.srt` —— `.jpn` 是播放器认的
/// 语言代码（PotPlayer 等按 ISO 639-2 找外挂字幕：`.chs` 中文、`.jpn` 日文），
/// 两份字幕会同时被加载、可以随时切换。
static JPN_SEPARATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 人声复核（Haas-ja 复查字幕）开关。默认【开】。
///
/// 背景：全量/精简模式第 4 步，whisper 把整段转写完之后，还有一道
/// 「人声闸」—— 拿另一个独立引擎 Haas-ja 把可疑段再听一遍，只听到
/// 拟声/空白的段判为幻觉丢弃。它明显提升字幕准确度（实测六素材幻觉
/// 23 条压到 5 条），代价是每段要单独跑一次识别（0.8~1 秒/段）。
///
/// 关掉 → 退回旧行为：只靠 VAD 划分的边界 + whisper 自己的输出，
/// 不做独立复核。快，但舔耳/接吻这类纯音效段更容易留下假字幕。
///
/// 子进程通过 ASMR_SPEECH_GATE 读到（"0" = 关，其它 = 开；
/// 这是 d_语音识别.py 与 whisper_split.py 里既有的约定）。
static SPEECH_GATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// 设置是否用人声复核（子进程通过 ASMR_SPEECH_GATE 读到）。
pub fn set_speech_gate(on: bool) {
    SPEECH_GATE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// 云端翻译端点（v1.40.9）。只有云端模式会用到。
///
/// 三个值都从界面输入框来，子进程通过 ASMR_LLM_BASE / ASMR_LLM_KEY /
/// ASMR_LLM_MODEL 读到。base 为空 → light_translate.py 仍走本地模型，
/// 所以这三个变量在其它模式下留空是安全的。
static LLM_BASE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
static LLM_KEY: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
static LLM_MODEL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
/// 云端提示词模式：asmr（默认）/ plain / 自定义文本。子进程通过 ASMR_LLM_PROMPT 读到。
static LLM_PROMPT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// 设置云端端点（地址 / 密钥 / 模型名）。空串表示不用云端。
pub fn set_llm(base: &str, key: &str, model: &str) {
    if let Ok(mut v) = LLM_BASE.lock() {
        *v = base.trim().to_string();
    }
    if let Ok(mut v) = LLM_KEY.lock() {
        *v = key.trim().to_string();
    }
    if let Ok(mut v) = LLM_MODEL.lock() {
        *v = model.trim().to_string();
    }
}

/// 设置云端提示词模式。空串按 asmr 处理。
pub fn set_llm_prompt(prompt: &str) {
    if let Ok(mut v) = LLM_PROMPT.lock() {
        *v = prompt.to_string();
    }
}

/// 读一个云端字段（拿锁失败时返回空串，宁可退回本地也不要崩）。
fn llm_get(m: &std::sync::Mutex<String>) -> String {
    m.lock().map(|v| v.clone()).unwrap_or_default()
}

/// 兼容模式用哪个 Vulkan 设备跑本地模型（v1.40.10）。
///
/// 空串 = 让 light_translate.py 的 pick_device() 按老规则自动挑
/// （非 N 卡独显 → 核显 → N 卡兜底 → CPU）。界面上选了具体设备就写
/// "Vulkan0" / "Vulkan1" 之类的 id，选「CPU」写 "none"。
/// 子进程通过 ASMR_LLAMA_DEVICE 读到。
static LLAMA_DEVICE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// 设置兼容模式的运行设备（空串 = 自动）。
pub fn set_llama_device(dev: &str) {
    if let Ok(mut v) = LLAMA_DEVICE.lock() {
        *v = dev.trim().to_string();
    }
}

/// 当前选定的运行设备（空串表示自动）。
pub fn llama_device() -> String {
    llm_get(&LLAMA_DEVICE)
}

/// Vulkan 设备信息：(id, 名字, 总显存 MiB, 空闲显存 MiB)。
pub type DevInfo = (String, String, i64, i64);

static DEV_CACHE: std::sync::Mutex<Option<Vec<DevInfo>>> = std::sync::Mutex::new(None);
static DEV_PROBING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// 取已探测到的 Vulkan 设备列表（还没探测完时返回 None）。
pub fn vulkan_devices() -> Option<Vec<DevInfo>> {
    DEV_CACHE.lock().ok().and_then(|g| g.clone())
}

/// 后台跑一次 `llama-server.exe --list-devices`，结果缓存起来。
///
/// 【为什么放后台】这个调用要 1~2 秒（它要初始化 Vulkan loader），
/// 在 UI 线程里同步跑会让窗口卡住。列表只有开机后第一次需要探测，
/// 之后一直用缓存。
pub fn probe_devices_async() {
    if DEV_PROBING.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if DEV_CACHE.lock().map(|g| g.is_some()).unwrap_or(false) {
        DEV_PROBING.store(false, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    std::thread::spawn(|| {
        let mut list: Vec<DevInfo> = Vec::new();
        let exe = std::env::current_exe().ok().and_then(|p| {
            p.parent()
                .map(|d| d.join("llama").join("llama-server.exe"))
        });
        if let Some(exe) = exe {
            if let Ok(o) = std::process::Command::new(&exe)
                .arg("--list-devices")
                .output()
            {
                for line in String::from_utf8_lossy(&o.stdout).lines() {
                    let t = line.trim();
                    if !t.starts_with("Vulkan") {
                        continue;
                    }
                    let Some((idx, rest)) = t.split_once(':') else {
                        continue;
                    };
                    let name = rest.split('(').next().unwrap_or("").trim().to_string();
                    let (mut total, mut free) = (0i64, 0i64);
                    if let Some(p) = rest.find('(') {
                        let inner = &rest[p + 1..];
                        // 形如 "11943 MiB, 11175 MiB free)"
                        let nums: Vec<i64> = inner
                            .split(|c: char| !c.is_ascii_digit())
                            .filter(|x| !x.is_empty())
                            .filter_map(|x| x.parse::<i64>().ok())
                            .collect();
                        if nums.len() >= 1 {
                            total = nums[0];
                        }
                        if nums.len() >= 2 {
                            free = nums[1];
                        }
                    }
                    list.push((idx.trim().to_string(), name, total, free));
                }
            }
        }
        if let Ok(mut g) = DEV_CACHE.lock() {
            *g = Some(list);
        }
        DEV_PROBING.store(false, std::sync::atomic::Ordering::Relaxed);
    });
}

/// 按 pick_device() 的老规则挑一个推荐设备 id；返回 None 表示推荐 CPU。
///
/// 【为什么在 Rust 里重写一遍】界面要在下拉里标出「推荐」那项，
/// 而真正的选择仍然在 Python 侧（pick_device 的 env 覆盖分支）。
/// 两边的判断规则必须一致，所以这里照抄 light_translate.py:pick_device
/// 的分支顺序：非 N 卡独显 → 核显 → N 卡兜底 → CPU。
/// 兼容模式的翻译模型是否已换成 E2B（→ 不再推荐 Vulkan 设备）。
fn has_gemma_model() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .map(|d| d.join("model").join("gemma-4-E2B-asmr-Q4_K_M.gguf").is_file())
        .unwrap_or(false)
}

pub fn recommend_device(list: &[DevInfo]) -> Option<String> {
    const MIN_FREE: i64 = 2560;

    // ★ v1.41.0：兼容模式的翻译模型换成了 E2B（3.4 GB Q4_K_M）。它在核显上
    //   比纯 CPU 还慢（共享内存带宽低，实测 1.53 s/句 vs CPU 0.85），
    //   所以这版直接推荐 CPU；想要 GPU 的用户在「运行设备」里手选。
    if has_gemma_model() {
        return None;
    }

    fn nvidia(name: &str) -> bool {
        let low = name.to_lowercase();
        ["nvidia", "geforce", "rtx", "quadro", "tesla"]
            .iter()
            .any(|k| low.contains(k))
    }

    fn integrated(name: &str, total: i64) -> bool {
        let low = name.to_lowercase();
        if [
            "rx ", "rx(", "radeon pro", "arc a", "arc b", "arc(tm) a", "arc(tm) b",
            "xe max", "quadro", "geforce", "rtx", "tesla",
        ]
        .iter()
        .any(|k| low.contains(k))
        {
            return false;
        }
        if [
            "uhd graphics", "iris", "vega", "radeon(tm) graphics", "radeon graphics",
            "780m", "760m", "740m", "680m", "660m",
        ]
        .iter()
        .any(|k| low.contains(k))
        {
            return true;
        }
        total > 16384
    }

    let non_n: Vec<&DevInfo> = list.iter().filter(|d| !nvidia(&d.1)).collect();
    // ① 非 N 卡独显
    for d in &non_n {
        if !integrated(&d.1, d.2) && d.3 >= MIN_FREE {
            return Some(d.0.clone());
        }
    }
    // ② 核显
    for d in &non_n {
        if integrated(&d.1, d.2) && d.3 >= MIN_FREE {
            return Some(d.0.clone());
        }
    }
    // ③ N 卡兜底
    for d in list {
        if d.3 >= MIN_FREE {
            return Some(d.0.clone());
        }
    }
    None
}

/// 设置是否生成日文字幕（子进程通过 ASMR_JPN_SUB 读到）。
pub fn set_jpn_sub(on: bool) {
    JPN_SUB.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// 设置日文是单独成文件、还是并进中文文件（子进程通过 ASMR_JPN_SEPARATE 读到）。
pub fn set_jpn_separate(on: bool) {
    JPN_SEPARATE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// 强杀当前正在跑的子进程（连同它的子进程树）。
///
/// 对应 Python 版的 proc.terminate() + taskkill /F /T /PID。
/// 用 /T 是因为 python.exe 可能又起了 ffmpeg 之类的孙进程，
/// 只杀父进程会留下孤儿占着显存。
///
/// 这个是【异步】的：返回时进程可能还没死透，文件句柄也没释放。
/// 所以调用方紧接着清理文件时要能容忍失败并重试（purge_process_files 有 4 轮重试）。
pub fn kill_current() -> bool {
    let pid = match CURRENT_PID.lock() {
        Ok(g) => *g,
        Err(_) => return false,
    };
    let Some(pid) = pid else {
        return false;
    };

    let mut cmd = std::process::Command::new("taskkill");
    cmd.args(["/F", "/T", "/PID", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW);
    let _ = cmd.spawn().and_then(|mut c| c.wait());

    if let Ok(mut slot) = CURRENT_PID.lock() {
        *slot = None;
    }
    true
}

type LineCallback = Arc<dyn Fn(&str) + Send + Sync + 'static>;

/// 挂起/恢复当前子进程（暂停按钮用）。
///
/// 用 ntdll 的 NtSuspendProcess / NtResumeProcess：一次挂起整个进程的
/// 所有线程，比逐个 SuspendThread 简单，也不会漏掉新起的线程。
/// 这两个函数未文档化，但自 XP 起就存在，行为稳定。
#[cfg(windows)]
fn nt_process_call(pid: u32, proc_name: &[u8]) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SUSPEND_RESUME};

    type NtFn = unsafe extern "system" fn(isize) -> i32;

    unsafe {
        let ntdll = GetModuleHandleA(b"ntdll.dll\0".as_ptr());
        if ntdll.is_null() {
            return false;
        }
        let f = GetProcAddress(ntdll, proc_name.as_ptr());
        let Some(f) = f else {
            return false;
        };
        let f: NtFn = std::mem::transmute(f);
        let handle = OpenProcess(PROCESS_SUSPEND_RESUME, 0, pid);
        if handle.is_null() {
            return false;
        }
        let rc = f(handle as isize);
        CloseHandle(handle);
        rc == 0
    }
}

/// 暂停当前阶段（挂起 python 子进程）。
pub fn suspend_current() -> bool {
    let pid = CURRENT_PID.lock().ok().and_then(|g| *g);
    match pid {
        Some(p) => nt_process_call(p, b"NtSuspendProcess\0"),
        None => false,
    }
}

/// 恢复当前阶段（继续被挂起的 python 子进程）。
pub fn resume_current() -> bool {
    let pid = CURRENT_PID.lock().ok().and_then(|g| *g);
    match pid {
        Some(p) => nt_process_call(p, b"NtResumeProcess\0"),
        None => false,
    }
}

/// 把一路管道里的内容按行抽出来，逐行交给回调。
///
/// 单调时钟的毫秒数（只用于比较「多久没有新输出」，绝对值无意义）。
///
/// 为什么不用 SystemTime：系统改时间/对时会让它倒退或跳变，
/// 看门狗会误判成「很久没输出」。Instant 单调，只进不退。
fn mono_ms() -> u64 {
    use std::sync::OnceLock;
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// 把攒在 pending 里的一段字节解成一行交给回调。
///
/// 用 lossy 兜底：run_script 里已经用 PYTHONIOENCODING 钉死了子进程的输出
/// 编码，但万一混进非 UTF-8 字节（比如脚本直接读了 GBK 文件），也只是那一行
/// 出现替换字符，不会中断整个流程。
fn emit_line(pending: &[u8], on_line: &LineCallback) {
    let s = String::from_utf8_lossy(pending);
    let t = s.trim();
    if !t.is_empty() {
        on_line(t);
    }
}

fn pump<R>(reader: R, on_line: LineCallback, tag: &'static str) -> thread::JoinHandle<()>
where
    R: Read + Send + 'static,
{
    thread::spawn(move || {
        let mut reader = BufReader::new(reader);
        // ★ v1.5.1（2026-12-07，用户 m40704 反馈「分离人声卡 48%」）：
        //   这里原来用 read_until(b'\n')，但 tqdm 的进度条是【\r 刷新】的，
        //   只有整条进度条跑完才写 '\r\n' —— 于是几十万字节的进度全卡在
        //   管道里读不到，stage_frac 恒 0，界面只能拿「已用/预估」冒充，
        //   于是死死钉在 48%（0.14 + 0.36×0.95）。
        //   改成按字节扫 \r 和 \n，每遇到分隔符就把攒着的一段吐出去。
        //   实测同一台机：旧逻辑 1 秒内命中 0 行，新逻辑 12 行、frac 0→1。
        let mut pending: Vec<u8> = Vec::with_capacity(4096);
        let mut buf = [0u8; 8192];

        loop {
            match reader.read(&mut buf) {
                // 读到 0 字节 = 管道关闭 = 子进程结束了这一路输出
                Ok(0) => break,
                Ok(n) => {
                    for &b in &buf[..n] {
                        if b == b'\n' || b == b'\r' {
                            if !pending.is_empty() {
                                emit_line(&pending, &on_line);
                                pending.clear();
                            }
                        } else if pending.len() < 262_144 {
                            // 上限 256 KB：正常一行不会这么长，真有就是某个
                            // 进程在狂喷不带分隔符的二进制，强制断开免得吃内存。
                            pending.push(b);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[{tag}] pipe read error: {e}");
                    break;
                }
            }
        }
        // 收尾：最后一段可能没有分隔符（比如脚本最后一行没换行）
        if !pending.is_empty() {
            emit_line(&pending, &on_line);
        }
    })
}

/// 跑一个 Python 脚本，把它的每一行输出实时交给 `on_line`。
///
/// 参数：
///   python_exe —— 解释器完整路径，例如 `D:\ASMRASR\env\python.exe`
///   work_dir   —— 工作目录，脚本里的相对路径（0pre/、1audio/ 之类）都基于它
///   script     —— 脚本文件名，例如 `a_提取音频.py`
///   on_line    —— 每读到一行就调用一次。注意：**它是在后台线程里被调用的**，
///                 回调里绝不能碰 UI 对象，只能往消息队列里塞。
///
/// 返回：子进程的退出码。
///
/// 这个函数会阻塞到子进程结束为止，所以要放在后台线程里调用。
pub fn run_script(
    python_exe: &str,
    work_dir: &str,
    script: &str,
    on_line: impl Fn(&str) + Send + Sync + 'static,
) -> Result<i32, String> {
    let mut cmd = Command::new(python_exe);
    cmd.arg(script)
        .current_dir(work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // ★ 强制子进程用 UTF-8 输出，不要依赖系统 locale。
        //
        // 为什么必须显式设：Python 在 Windows 下默认按系统 locale 决定 stdout
        // 编码（中文系统 = GBK）。但 GBK 还是 UTF-8 取决于【环境变量】是否被设过
        // —— 用户环境里可能有 PYTHONIOENCODING，也可能没有。
        // 赌环境 = 一半机器会乱码。所以这里直接钉死 UTF-8，Rust 端也按 UTF-8 解，
        // 两边约定明确，跟系统是什么语言、外面设过什么变量都无关。
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")   // 关掉块缓冲，保证输出实时送出
        // 数据目录：脚本里的 0pre/1audio/2vad/3asr 是相对路径，而 cwd 是
        // 程序目录（脚本要能找到 model/、ffmpeg/）。装进 Program Files 时
        // 程序目录不可写，所以由这个变量把「该往哪写」告诉 Python。
        .env("ASMR_DATA_DIR", crate::config::data_dir())
        // 界面选的运行模式 → 传给 Python（见 LITE_MODE 的注释）。
        // 每次都给值（"0"/"1"）而不是只在精简时设，这样切换模式后
        // 下一个阶段的子进程不会残留上一次的设置。
        .env(
            "ASMR_LITE",
            if LITE_MODE.load(std::sync::atomic::Ordering::Relaxed) {
                "1"
            } else {
                "0"
            },
        )
        // ★ 测速后用户选择「换成纯 CPU」→ 让翻译脚本跳过 Vulkan。
        //   每次都给值（"cpu"/""），避免上一次的选择残留到下一次运行。
        .env(
            "ASMR_FORCE_DEVICE",
            if FORCE_CPU.load(std::sync::atomic::Ordering::Relaxed) {
                "cpu"
            } else {
                ""
            },
        )
        // 是否写日文字幕（见 JPN_SUB 的注释）。
        // 同样每次都给值，避免上一个阶段/上一次运行设置残留。
        .env(
            "ASMR_JPN_SUB",
            if JPN_SUB.load(std::sync::atomic::Ordering::Relaxed) {
                "1"
            } else {
                "0"
            },
        )
        // 日文是单独成文件还是并进中文（见 JPN_SEPARATE 的注释）。
        .env(
            "ASMR_JPN_SEPARATE",
            if JPN_SEPARATE.load(std::sync::atomic::Ordering::Relaxed) {
                "1"
            } else {
                "0"
            },
        )
        // 是否用人声复核（见 SPEECH_GATE 的注释）。
        // ★ 必须【每次都给值】：不给的话环境变量继承自父进程，
        //   用户关掉之后可能还残留着上一轮的值。
        //   "0" = 关（退回旧的纯 VAD 模式），"1" = 开（Haas-ja 复核）。
        .env(
            "ASMR_SPEECH_GATE",
            if SPEECH_GATE.load(std::sync::atomic::Ordering::Relaxed) {
                "1"
            } else {
                "0"
            },
        )
        // ★ v1.40.9：云端翻译端点（只有兼容/云端模式用得到）。
        //   每次都显式给值 —— 空串就是「走本地模型」，不能让上一轮的
        //   残留值把本地模式劫持到云端去。
        .env("ASMR_LLM_BASE", llm_get(&LLM_BASE))
        .env("ASMR_LLM_KEY", llm_get(&LLM_KEY))
        .env("ASMR_LLM_MODEL", llm_get(&LLM_MODEL))
        .env("ASMR_LLM_PROMPT", llm_get(&LLM_PROMPT))
        // ★ v1.40.10：兼容模式用哪块 Vulkan 设备跑本地模型。
        //   空串 = 自动（非 N 卡独显 → 核显 → N 卡 → CPU）；
        //   "Vulkan0"/"Vulkan1" = 用户在下拉里指定；"none" = 强制 CPU。
        .env("ASMR_LLAMA_DEVICE", llm_get(&LLAMA_DEVICE))
        // ★ 诊断开关：诊断版编译时（config::DIAG_MODE = true）传 1，
        //   让 d_语音识别.py 把崩溃现场逐行写进 _诊断.txt。
        //   正式版传 0，Python 侧所有诊断代码直接跳过（不写文件、不起子进程）。
        .env(
            "ASMR_DIAG",
            if crate::config::DIAG_MODE { "1" } else { "0" },
        )
        // 程序目录不可写时（装进了 Program Files），Python 会试着把
        // __pycache__ 写到脚本旁边，每次启动都失败一次、还刷一行警告。
        // 这种情况直接关掉字节码缓存；可写时保留，启动能快点。
        .env(
            "PYTHONDONTWRITEBYTECODE",
            if crate::config::data_dir() == crate::config::work_dir() {
                "0"
            } else {
                "1"
            },
        )
        .creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动失败 {python_exe} {script}: {e}"))?;

    // 记下 PID，供 kill_current() 强杀用。
    // 为什么需要：用户点「停止」时，Python 版的作法是 taskkill /F /T /PID
    // 把整棵进程树杀掉，而不是等它自己结束 —— 那几个脚本跑模型时
    // 一跑就是几十分钟，软停止等于停不下来。
    {
        let id = child.id();
        if let Ok(mut slot) = CURRENT_PID.lock() {
            *slot = Some(id);
        }
    }

    // 用 take() 把管道的所有权拿走，这样 child 之后还能自由 wait()
    // （如果只 as_ref() 借用，后面 wait() 会撞借用检查）
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "拿不到 stdout 管道".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "拿不到 stderr 管道".to_string())?;

    // ★ v1.5.1（m40585）：看门狗。
    //
    //   实测反馈：精简模式第 3 步「分离人声」如果 UVR / BS-RoFormer
    //   在驱动层卡住，子进程会一直不退出、也不再有输出 —— 而界面上
    //   的进度条同时被 clamp 在 48%，用户只能干等一小时。
    //
    //   这里用「最后一行输出的时刻」做心跳：超过 WATCHDOG_IDLE_SECS
    //   秒一行都没有，就判定卡死，杀掉整棵进程树并报错。
    //
    //   阈值取 600 秒的理由：
    //     · 分离人声的心跳是每 3 秒一行（b_分离人声.py 的 Heartbeat），
    //       10 分钟没动静必然是死了；
    //     · 兼容模式翻译单句退化重试最坏静默 3 次 × 120 秒 = 360 秒，
    //       600 秒留了足够余量，不会误杀在重试的句子。
    const WATCHDOG_IDLE_SECS: u64 = 600;
    let beat = Arc::new(AtomicU64::new(0u64));
    let beat_cb = Arc::clone(&beat);
    let inner: LineCallback = Arc::new(on_line);
    let cb: LineCallback = Arc::new(move |s: &str| {
        beat_cb.store(mono_ms(), Ordering::Relaxed);
        inner(s);
    });

    let h_out = pump(stdout, Arc::clone(&cb), "stdout");
    let h_err = pump(stderr, Arc::clone(&cb), "stderr");

    // 轮询两路读线程是否结束（管道关闭 = 子进程退出），顺便看门狗。
    let t0 = std::time::Instant::now();
    loop {
        if h_out.is_finished() && h_err.is_finished() {
            break;
        }
        let last = beat.load(Ordering::Relaxed);
        let idle = if last == 0 {
            // 一行都还没读到：从 spawn 之后开始算
            t0.elapsed().as_secs()
        } else {
            mono_ms().saturating_sub(last) / 1000
        };
        if idle > WATCHDOG_IDLE_SECS {
            let msg = format!(
                "[看门狗] 已经 {idle} 秒没有任何输出，判定为卡死，已强制结束：{script}"
            );
            kill_current();
            // 收尸：杀完之后管道会关闭，两个读线程应当很快退出
            let _ = h_out.join();
            let _ = h_err.join();
            if let Ok(mut slot) = CURRENT_PID.lock() {
                *slot = None;
            }
            return Err(msg);
        }
        thread::sleep(std::time::Duration::from_millis(500));
    }
    // 两路都结束了，join 会立刻返回
    if h_out.join().is_err() {
        return Err("stdout 读取线程 panic".to_string());
    }
    if h_err.join().is_err() {
        return Err("stderr 读取线程 panic".to_string());
    }

    let status = child
        .wait()
        .map_err(|e| format!("等待子进程退出失败: {e}"))?;

    // 进程已经退了，把 PID 记空 —— 否则下次点「停止」会去 taskkill 一个
    // 已经不存在（甚至可能被系统复用了）的 PID。
    if let Ok(mut slot) = CURRENT_PID.lock() {
        *slot = None;
    }

    Ok(status.code().unwrap_or(-1))
}

// ── 剪贴板直读（v1.40.10）────────────────────────────────────
//
// 为什么不用 egui 的粘贴：用户反馈「密钥复制不进去」。
// egui 的粘贴要靠 winit 把 Ctrl+V 翻译成 Event::Paste 再去问剪贴板，
// 中间任何一环（焦点、快捷键表、输入法拦截）掉链子就静默失败。
// 这个函数直接问 Windows 要 CF_UNICODETEXT，优先级完全在我们手里。
//
// 返回空串 = 剪贴板里没有文本 / 被别的程序占着。
#[cfg(windows)]
pub fn clipboard_text() -> String {
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard,
    };
    use windows_sys::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
    const CF_UNICODETEXT: u32 = 13;
    unsafe {
        if IsClipboardFormatAvailable(CF_UNICODETEXT) == 0 {
            return String::new();
        }
        // 剪贴板是全局独占资源，别的程序占着时会失败，重试几次
        let mut opened = false;
        for _ in 0..8 {
            if OpenClipboard(std::ptr::null_mut()) != 0 {
                opened = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        if !opened {
            return String::new();
        }
        let h = GetClipboardData(CF_UNICODETEXT);
        if h.is_null() {
            CloseClipboard();
            return String::new();
        }
        let p = GlobalLock(h) as *const u16;
        if p.is_null() {
            CloseClipboard();
            return String::new();
        }
        let bytes = GlobalSize(h);
        let cap = bytes / 2;
        let mut n = 0usize;
        while n < cap && *p.add(n) != 0 {
            n += 1;
        }
        let out = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
        GlobalUnlock(h);
        CloseClipboard();
        out
    }
}

#[cfg(not(windows))]
pub fn clipboard_text() -> String {
    String::new()
}

// ── 云端端点配置（v1.40.10）───────────────────────────────────
//
// 用户要求的：地址 / 模型 / 密钥每次重启都要重填，太烦。
// 这里存成程序目录下的 cloud_eps.tsv，点一下就能切回来。
//
// 密钥不落明文：走 Windows DPAPI（CryptProtectData，用户级）。
// 只有「同一台机器 + 同一个 Windows 账户」解得开；换机器读出来
// 是解不开的密文，这里返回空串 + key_locked=true，让用户重填，
// 而不是甩一个他看不懂的错误。
//
// 文件格式：一行一条，TAB 分隔 `名字<TAB>base<TAB>model<TAB>hex密文`。
// 不引 serde：4 个字段不值得多一个依赖，手写解析也坏不了。

#[derive(Clone, Debug, Default)]
pub struct CloudEp {
    pub name: String,
    pub base: String,
    pub model: String,
    /// 明文密钥，只在内存里活，不写盘
    pub key: String,
    /// true = 有密文但解不开（换了机器 / 换了账户）
    pub key_locked: bool,
}

fn cloud_path() -> std::path::PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("cloud_eps.tsv")
}

fn to_hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push(H[(x >> 4) as usize] as char);
        s.push(H[(x & 15) as usize] as char);
    }
    s
}

fn from_hex(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() % 2 != 0 {
        return None;
    }
    let one = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut v = Vec::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        v.push((one(b[i])? << 4) | one(b[i + 1])?);
    }
    Some(v)
}

#[cfg(windows)]
fn dpapi_enc(data: &[u8]) -> Option<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };
    if data.is_empty() {
        return Some(Vec::new());
    }
    unsafe {
        let mut inb = CRYPT_INTEGER_BLOB {
            cbData: data.len() as u32,
            pbData: data.as_ptr() as *mut u8,
        };
        let mut outb = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        let ok = CryptProtectData(
            &mut inb,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut outb,
        );
        if ok == 0 {
            return None;
        }
        let v = std::slice::from_raw_parts(outb.pbData, outb.cbData as usize).to_vec();
        LocalFree(outb.pbData as *mut _);
        Some(v)
    }
}

#[cfg(windows)]
fn dpapi_dec(data: &[u8]) -> Option<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };
    if data.is_empty() {
        return Some(Vec::new());
    }
    unsafe {
        let mut inb = CRYPT_INTEGER_BLOB {
            cbData: data.len() as u32,
            pbData: data.as_ptr() as *mut u8,
        };
        let mut outb = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        let ok = CryptUnprotectData(
            &mut inb,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut outb,
        );
        if ok == 0 {
            return None;
        }
        let v = std::slice::from_raw_parts(outb.pbData, outb.cbData as usize).to_vec();
        LocalFree(outb.pbData as *mut _);
        Some(v)
    }
}

#[cfg(not(windows))]
fn dpapi_enc(data: &[u8]) -> Option<Vec<u8>> {
    Some(data.to_vec())
}
#[cfg(not(windows))]
fn dpapi_dec(data: &[u8]) -> Option<Vec<u8>> {
    Some(data.to_vec())
}

/// 从 base 里抠一个适合当名字的短标签：`https://api.deepseek.com/v1` → `api.deepseek.com`
pub fn cloud_name_of(base: &str) -> String {
    let s = base.trim();
    let s = s.split("://").nth(1).unwrap_or(s);
    let host = s.split('/').next().unwrap_or(s);
    if host.is_empty() {
        "未命名".to_string()
    } else {
        host.to_string()
    }
}

/// 读全部已存端点。文件不存在 / 读不动都返回空列表，不报错。
pub fn cloud_load() -> Vec<CloudEp> {
    let txt = match std::fs::read_to_string(cloud_path()) {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    for raw in txt.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            continue;
        }
        let (key, locked) = match from_hex(f[3]).and_then(|b| dpapi_dec(&b)) {
            Some(k) if !k.is_empty() => (String::from_utf8_lossy(&k).to_string(), false),
            Some(_) => (String::new(), false),
            None => (String::new(), true),
        };
        out.push(CloudEp {
            name: f[0].to_string(),
            base: f[1].to_string(),
            model: f[2].to_string(),
            key,
            key_locked: locked,
        });
    }
    out
}

/// 整个列表写回。密钥在这里才加密，调用方传的是明文。
pub fn cloud_store(list: &[CloudEp]) -> bool {
    let mut buf = String::new();
    buf.push_str("# ASMR 翻译器 · 云端端点配置（密钥为 DPAPI 密文，换机器读不出来）\n");
    for e in list {
        let base = e.base.trim();
        if base.is_empty() {
            continue;
        }
        // 解不开的密文：保持原样重写回去是做不到的（明文已丢），
        // 这种情况把密钥字段留空，等于让用户重填一次。
        let hexkey = match dpapi_enc(e.key.as_bytes()) {
            Some(ct) => to_hex(&ct),
            None => String::new(),
        };
        buf.push_str(&format!(
            "{}\t{}\t{}\t{}\n",
            e.name.replace(['\t', '\n', '\r'], " "),
            base,
            e.model.trim(),
            hexkey
        ));
    }
    std::fs::write(cloud_path(), buf).is_ok()
}

/// 保存/更新一条。base 相同就覆盖（改名也一起改）。
pub fn cloud_upsert(base: &str, model: &str, key: &str) -> bool {
    let base = base.trim();
    if base.is_empty() {
        return false;
    }
    let mut list = cloud_load();
    if let Some(e) = list.iter_mut().find(|e| e.base.trim() == base) {
        e.model = model.trim().to_string();
        if !key.is_empty() {
            e.key = key.to_string();
        }
        e.name = cloud_name_of(base);
        e.key_locked = false;
    } else {
        list.push(CloudEp {
            name: cloud_name_of(base),
            base: base.to_string(),
            model: model.trim().to_string(),
            key: key.to_string(),
            key_locked: false,
        });
    }
    cloud_store(&list)
}

pub fn cloud_remove(base: &str) -> bool {
    let base = base.trim();
    let mut list = cloud_load();
    let before = list.len();
    list.retain(|e| e.base.trim() != base);
    if list.len() == before {
        return false;
    }
    cloud_store(&list)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 模拟「分块到达、块与块之间没有换行符」的管道 —— 这正是 tqdm 的行为。
    ///
    /// 每块都以 `\r` 开头（tqdm 回车刷新），块内没有 `\n`；
    /// 只在整个进度条结束时才出现 `\r\n`。
    struct Trickle {
        chunks: Vec<&'static [u8]>,
        i: usize,
        /// 第 3 次 read（也就是 EOF 那次）时，on_line 已经收到了几行
        seen_at_eof: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        seen: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl std::io::Read for Trickle {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.i >= self.chunks.len() {
                return Ok(0);
            }
            if self.i == self.chunks.len() - 1 {
                // 最后一块（这里是 EOF 前的那一块）被取走时，前面几块
                // 早就该交出去了 —— 旧实现到这一刻还是 0 行。
                let n = self
                    .seen
                    .load(std::sync::atomic::Ordering::SeqCst);
                self.seen_at_eof
                    .store(n, std::sync::atomic::Ordering::SeqCst);
            }
            let c = self.chunks[self.i];
            buf[..c.len()].copy_from_slice(c);
            self.i += 1;
            Ok(c.len())
        }
    }

    // ★ v1.5.1 回归测试（用户 m40704 反馈「分离人声卡 48%，一个小时不动」）。
    //
    //   audio_separator 的 BS-RoFormer 走 mdxc 架构，mdxc_separator.py:320 就是
    //       for i in tqdm(range(0, mix.shape[1], step)):
    //   它会每 0.1 秒往 stderr 写一行 '\r 45%|█████| 78/173 [00:30<00:45, 2.5it/s]'。
    //   tqdm 用 \r 刷新、不写换行，只有整条进度条跑完才补一个 '\r\n'。
    //
    //   旧实现是 read_until(b'\n') —— 它要看到换行才返回，于是几十万字节的
    //   进度全积压在管道里，一整步分离期间 stage_frac 恒为 0，界面只能拿
    //   「已用/预估」冒充进度，0.14 + 0.36×0.95 恰好 = 0.48，死死钉在 48%。
    //
    //   实测（H:\_asmr\_tools\t_pipe2.py / t_pipe3.py，同一台机、同样的
    //   tqdm 子进程）：旧逻辑 1 秒内命中 0 行；新逻辑命中 12 行，frac 0→1。
    #[test]
    fn pump_emits_cr_progress_before_eof() {
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen_at_eof = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let reader = Trickle {
            chunks: vec![
                b"\r 10%|\xe2\x96\x88| 2/20 [00:00<00:01, 19.8it/s]",
                b"\r 50%|\xe2\x96\x88\xe2\x96\x88| 10/20 [00:01<00:01, 19.8it/s]",
                b"\r100%|\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88| 20/20 [00:02<00:00, 19.9it/s]\r\n",
            ],
            i: 0,
            seen_at_eof: std::sync::Arc::clone(&seen_at_eof),
            seen: std::sync::Arc::clone(&seen),
        };

        let lines: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let l2 = std::sync::Arc::clone(&lines);
        let s2 = std::sync::Arc::clone(&seen);
        let cb: LineCallback = std::sync::Arc::new(move |s: &str| {
            s2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            l2.lock().unwrap().push(s.to_string());
        });

        pump(reader, cb, "test").join().unwrap();

        // 关键断言：还没到 EOF，第一块就已经交出去了。
        //   旧实现（read_until(b'\n')）在这一刻是 0 —— 它要等到 EOF 才把
        //   攒了一整步的进度一次性吐出来，界面于是全程拿不到 stage_frac。
        //   为什么是 1 而不是 2：BufReader 会预读，第 N 次 read 时底层只
        //   下发了第 N 块，第 N-1 块刚好在那时被分隔符切出来。
        let n_before_eof = seen_at_eof.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            n_before_eof >= 1,
            "读到 EOF 之前就应该已经有进度行交出去（旧实现是 0，那正是进度条卡死的根因），实际 {n_before_eof}"
        );

        let v = lines.lock().unwrap();
        assert_eq!(v.len(), 3, "三条 tqdm 进度行都要收到，实际：{:?}", *v);
        assert!(v[0].contains("2/20"), "第 1 行内容不对：{}", v[0]);
        assert!(v[1].contains("10/20"), "第 2 行内容不对：{}", v[1]);
        assert!(v[2].contains("20/20"), "第 3 行内容不对：{}", v[2]);
        // 空行/纯分隔符不能变成回调（否则界面「当前动作」会被刷成空白）
        assert!(v.iter().all(|s| !s.trim().is_empty()));
    }

    // 最后一行没有换行符（脚本末尾少写一个 \n）也要交出去，不然日志会丢最后一句。
    #[test]
    fn pump_flushes_tail_without_separator() {
        let lines: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let l2 = std::sync::Arc::clone(&lines);
        let cb: LineCallback = std::sync::Arc::new(move |s: &str| {
            l2.lock().unwrap().push(s.to_string());
        });
        let cursor = std::io::Cursor::new(b"first line\nlast line no newline".to_vec());
        pump(cursor, cb, "test").join().unwrap();
        let v = lines.lock().unwrap();
        assert_eq!(v.len(), 2, "实际：{:?}", *v);
        assert_eq!(v[0], "first line");
        assert_eq!(v[1], "last line no newline");
    }

    // 「停止」按钮要能真的停下正在跑的脚本。
    //
    // 这个测试的存在理由：脚本跑模型一次几十分钟，软停止（等它自己结束）
    // 等于没停。用户点停止时必须用 taskkill 把整棵进程树干掉。
    // 这条路径涉及真实的进程创建和强杀，光看代码看不出来对不对。
    #[test]
    fn kill_current_really_kills_the_child() {
        let dir = std::env::temp_dir().join("asmr_kill_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 一个会睡很久的脚本，模拟跑模型的阶段
        std::fs::write(
            dir.join("_sleep.py"),
            "import time\nprint('started', flush=True)\ntime.sleep(120)\n",
        )
        .unwrap();

        let py = crate::config::python_exe().to_string();
        let wd = dir.to_string_lossy().to_string();

        let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s2 = started.clone();

        let handle = std::thread::spawn(move || {
            run_script(&py, &wd, "_sleep.py", move |_line| {
                s2.store(true, std::sync::atomic::Ordering::SeqCst);
            })
        });

        // 等它真的跑起来（最长 15 秒）
        let t0 = std::time::Instant::now();
        while !started.load(std::sync::atomic::Ordering::SeqCst)
            && t0.elapsed().as_secs() < 15
        {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(
            started.load(std::sync::atomic::Ordering::SeqCst),
            "子进程没能启动，测试前提不成立"
        );

        // 强杀
        assert!(kill_current(), "kill_current 应该报告杀掉了东西");

        // run_script 应该很快返回，而不是等到 120 秒
        let t1 = std::time::Instant::now();
        let result = handle.join().expect("后台线程 panic 了");
        let took = t1.elapsed().as_secs();

        assert!(
            took < 20,
            "杀掉之后应该马上返回，实际等了 {took} 秒 —— 说明没杀成功"
        );
        match result {
            Ok(code) => assert_ne!(code, 0, "被强杀的进程退出码不该是 0"),
            Err(_) => {} // 也算失败，可以接受
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    // kill_current 在没有子进程时不能 panic，应该老老实实返回 false
    #[test]
    fn kill_current_without_child_is_false() {
        // 先确保没有残留
        if let Ok(mut slot) = CURRENT_PID.lock() {
            *slot = None;
        }
        assert!(!kill_current(), "没有子进程时应该返回 false");
    }
    // ── v1.40.10 云端端点：DPAPI 往返 + 存取 ──
    #[test]
    fn cloud_eps_roundtrip() {
        let secret = "sk-abcdef0123456789abcdef0123456789";
        let ct = dpapi_enc(secret.as_bytes()).expect("DPAPI 加密不该失败");
        assert_ne!(ct, secret.as_bytes(), "密文不能等于明文");
        let pt = dpapi_dec(&ct).expect("DPAPI 解密不该失败");
        assert_eq!(String::from_utf8_lossy(&pt), secret);

        // hex 编解码往返
        assert_eq!(from_hex(&to_hex(secret.as_bytes())).unwrap(), secret.as_bytes());
        assert!(from_hex("abc").is_none(), "奇数字节应判无效");
        assert!(from_hex("zz").is_none(), "非 hex 应判无效");

        // 名字提取
        assert_eq!(cloud_name_of("https://api.deepseek.com/v1"), "api.deepseek.com");
        assert_eq!(cloud_name_of("http://127.0.0.1:8080/v1"), "127.0.0.1:8080");
        assert_eq!(cloud_name_of(""), "未命名");
    }

    // 端到端：真写盘 + 真读回（不是只测内存）
    #[test]
    fn cloud_eps_file_roundtrip() {
        let base = "https://api.example-test.com/v1";
        let model = "test-model-x";
        let key = "sk-file-roundtrip-1234567890";
        let _ = std::fs::remove_file(cloud_path());
        assert!(cloud_upsert(base, model, key), "写盘应成功");
        assert!(cloud_path().exists(), "cloud_eps.tsv 应已生成");

        let list = cloud_load();
        let hit = list.iter().find(|e| e.base == base).expect("应能读回刚存的地址");
        assert_eq!(hit.model, model);
        assert_eq!(hit.key, key, "密钥应能解回原文");
        assert!(!hit.key_locked, "本机应能解锁");

        // 覆盖同 base 不应产生两条
        assert!(cloud_upsert(base, "m2", "sk-second"));
        let list2 = cloud_load();
        assert_eq!(list2.iter().filter(|e| e.base == base).count(), 1, "同地址应覆盖不重复");
        assert_eq!(list2.iter().find(|e| e.base == base).unwrap().key, "sk-second");

        // 删除
        assert!(cloud_remove(base));
        assert!(cloud_load().iter().all(|e| e.base != base));
        let _ = std::fs::remove_file(cloud_path());
    }

}
