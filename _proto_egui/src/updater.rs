//! 版本检查与自动更新
//!
//! 设计目标（用户 2026-10-31 定：方案 C）：
//!   1. 启动后台静默检查，有新版本就在界面顶部显示一条横幅
//!   2. 点「立即更新」尝试程序内下载（进度条），下完直接运行安装包
//!   3. 下载失败（常见：国内连不上 GitHub）就退回「打开下载页」，
//!      页面上给出网盘镜像链接，用户自己挑一个能下载的
//!
//! 网络请求不引第三方 HTTP 库：优先用系统自带的 `curl.exe`
//! （Windows 10 1803+ 一定有），没有就退回 PowerShell 的
//! `Invoke-WebRequest`。两者都失败则直接报错，不阻塞主线程 ——
//! 检查发生在后台线程，结果通过 channel 回传。

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

/// ★ 用户实测反馈「每次打开都闪过一个黑窗口」—— 根因就在这里。
///
///   本文件启动 2 秒后会自动检查更新，走的是 `curl.exe`（老系统退
///   PowerShell）。这些子进程如果【不带 CREATE_NO_WINDOW】，Windows 就会
///   给它们开一个黑色控制台窗口，在界面上闪一下。
///
///   v1.28 加入自动更新时漏了这个标志；同一时期 softsub.rs 的 ffmpeg
///   探测也漏了。凡是起子进程的地方都必须带，一个都不能漏。
///
/// 下面给 Command 加一个 `.no_window()` 扩展方法，各调用点串上即可。
#[cfg(windows)]
trait NoWindow {
    fn no_window(&mut self) -> &mut Self;
}

#[cfg(windows)]
impl NoWindow for Command {
    fn no_window(&mut self) -> &mut Self {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        self.creation_flags(CREATE_NO_WINDOW)
    }
}

#[cfg(not(windows))]
trait NoWindow {
    fn no_window(&mut self) -> &mut Self;
}

#[cfg(not(windows))]
impl NoWindow for Command {
    fn no_window(&mut self) -> &mut Self {
        self
    }
}

/// 版本清单地址。
///
/// 放 Gitee 而不是 GitHub 的原因：`raw.githubusercontent.com` 在国内
/// 绝大多数网络下直接连不上，用户拿到的将永远是「检查失败」。
pub const VERSION_URL: &str = "https://gitee.com/aaa15/asmr-translator/raw/main/version.json";

/// 项目主页（下载页兜底用）
pub const RELEASES_PAGE: &str = "https://gitee.com/aaa15/asmr-translator";

/// 一次检查结果
#[derive(Debug, Clone)]
pub struct UpdateInfo {
    /// 远端最新版本号，如 "1.28"
    pub version: String,
    /// 更新说明（可空）
    pub notes: String,
    /// 主下载地址（安装包直链）
    pub download_url: String,
    /// 备用镜像：(名字, 地址)，一般是百度网盘 / 夸克网盘
    pub mirrors: Vec<(String, String)>,
    /// ★ 环境包补丁（v1.30 起）。
    ///
    /// 背景：老用户装的是 1.29 那版运行环境包，里面**没有 Haas-ja 模型**
    /// （459 MB）。只更新主程序的话，Haas-ja 加载失败会静默降级到 SenseVoice ——
    /// 功能不坏，但拿不到这次识别准确率的提升。
    ///
    /// 重下 12 GB 全量环境包对老用户太贵，所以单独做一个 490 MB 的补丁包。
    /// 清单里给出版本和地址，程序自己判断「我缺不缺」再决定提示。
    pub runtime_patch: Option<RuntimePatch>,
    /// ★ v1.5 起：翻译模型包。
    ///
    /// 背景：兼容模式的翻译模型从 Hy-MT2-1.8B（1.1 GB）换成
    /// Gemma-4-E2B 微调版（3.4 GB），而它放在 8.97 GB 的运行环境包里。
    /// 老用户升级时不该为了一个模型重下整个环境包 —— 所以单独发一个
    /// 3.4 GB 的模型包，由「立即更新」一起下载、一起静默安装。
    ///
    /// 本地已经有新模型的（全新安装环境包的用户）不会用到这一段。
    pub model_pack: Option<RuntimePatch>,
    /// ★ v1.5.2 起：模型增量补丁。
    ///
    /// 模型每轮微调都重发 3.14 GB 太贵。实测同一个 base model 的两版
    /// 有 67.68% 字节完全相同，用 xdelta3 做差分只要下 713 MB。
    ///
    /// 能不能用这张补丁，取决于本地模型的 sha256 是否等于 `from_hash`；
    /// 不匹配就走 `model_pack` 全量。详见 `model_patch` 模块。
    pub model_patch: Option<crate::model_patch::ModelPatch>,
}

/// 环境包补丁
#[derive(Debug, Clone)]
pub struct RuntimePatch {
    /// 这个补丁对应的环境包版本，如 "1.30.0"
    pub version: String,
    /// 补丁包下载地址
    pub url: String,
    /// 补丁包大小（MB），用来在界面上给用户预期
    pub size_mb: u32,
    /// 补丁说明
    pub notes: String,
    /// 目标文件的 sha256（可选，v1.6 起 model_pack 会带）。
    ///
    /// 用来判断「本地是不是已经就是这个包里的东西」——
    /// 只看文件在不在是不够的：装了 1.5 的用户模型是 v7q，
    /// 文件存在但内容旧，以前会被误判成「已是最新」而永远不更新。
    pub sha256: Option<String>,
}

impl UpdateInfo {
    /// 有没有比 `current` 新
    ///
    /// ★ v1.5：版本号规则由用户定 —— 加了功能就 +0.1（1.4 → 1.5），
    ///   打补丁就 +0.01（1.5 → 1.5.1），**不补尾零**。
    ///   这种编号按数字逐段比较会出错：1.5 会被判成比 1.40.8 旧（5 < 40），
    ///   老用户就永远收不到更新提示。
    ///   服务器的 version.json 永远指向最新发布，所以这里只判「不同」。
    pub fn is_newer_than(&self, current: &str) -> bool {
        let (a, b) = (self.version.trim(), current.trim());
        if a.is_empty() || a == b {
            return false;
        }
        // ★ 只在服务器版本「数值上更新」时提示。
        //   之前写成「只要和本地不同就提示」，结果本机装 1.5、服务器还是 1.40.8 时，
        //   弹窗把降级说成「发现新版本 v1.40.8（当前 v1.5）」，纯属误导。
        //   数值相等但写法不同（1.5 与 1.5.0）也不提示 —— 否则会反复弹同一个窗。
        version_cmp(a, b) == std::cmp::Ordering::Greater
    }
}

/// 语义化版本比较（只处理 1 ~ 4 段数字，忽略前面的 v）
pub fn version_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    fn parse(v: &str) -> Vec<u64> {
        let t = v.trim().trim_start_matches('v').trim_start_matches('V');
        let mut segs: Vec<String> = t
            .split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        // ★ 归一化老编号：1.40 ~ 1.49 整段都是「1.4」那一代
        //   （历史上 1.40.8 就是 1.4 的第 8 个补丁）。
        //   不归一的话 "1.5" 拆成 [1,5]、"1.40.8" 拆成 [1,40,8]，
        //   逐段比 5 < 40，1.5 就被判成更旧 —— 老用户永远收不到更新提示。
        //   归一后：1.5 > 1.4 ✓、1.40.8 > 1.40.7 ✓、1.41 与 1.40.8 同代 ✓
        if segs.len() >= 2 && segs[0] == "1" {
            if let Ok(minor) = segs[1].parse::<u64>() {
                if (40..=49).contains(&minor) {
                    segs[1] = "4".to_string();
                } else if (50..=59).contains(&minor) && segs[1].len() == 2 {
                    // ★ "1.5x" 是 1.5 的第 x 个补丁的紧凑写法（"1.51" == "1.5.1"）：
                    //   老客户端纯数值比较 [1,51] > [1,40,8] 能收到更新；
                    //   新客户端拆成 [1,5,x] 才不会自己提示自己。
                    let last = minor % 10;
                    segs[1] = "5".to_string();
                    segs.insert(2, last.to_string());
                }
            }
        }
        segs.iter().map(|s| s.parse::<u64>().unwrap_or(0)).collect()
    }
    let (va, vb) = (parse(a), parse(b));
    let n = va.len().max(vb.len());
    for i in 0..n {
        let x = va.get(i).copied().unwrap_or(0);
        let y = vb.get(i).copied().unwrap_or(0);
        if x != y {
            return x.cmp(&y);
        }
    }
    std::cmp::Ordering::Equal
}

/// 从 JSON 文本里抠出一个字符串字段（不引 serde，用最朴素的定位）。
///
/// 只支持 `"key": "value"` 这种扁平结构 —— version.json 是我们自己写的，
/// 不需要完整 JSON 解析器。找不到返回 None。
fn json_str(raw: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let pos = raw.find(&pat)?;
    let rest = &raw[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let mut chars = after.char_indices();
    // 找起始引号
    let (start, _) = chars.find(|(_, c)| *c == '"')?;
    let body = &after[start + 1..];
    let mut out = String::new();
    let mut esc = false;
    for c in body.chars() {
        if esc {
            out.push(match c {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                other => other,
            });
            esc = false;
        } else if c == '\\' {
            esc = true;
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

/// 抠出 `"mirrors": [ {"name":"", "url":""}, ... ]` 里的每一项
fn json_mirrors(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(pos) = raw.find("\"mirrors\"") else {
        return out;
    };
    let rest = &raw[pos..];
    // 截到匹配的 ] 为止（够用：镜像数组里不会有嵌套方括号）
    let Some(end) = rest.find(']') else {
        return out;
    };
    let arr = &rest[..end];
    for chunk in arr.split('{').skip(1) {
        let name = json_str(chunk, "name");
        let url = json_str(chunk, "url");
        if let (Some(n), Some(u)) = (name, url) {
            if !u.trim().is_empty() {
                out.push((n, u));
            }
        }
    }
    out
}

/// 解析 version.json
pub fn parse_manifest(raw: &str) -> Option<UpdateInfo> {
    let version = json_str(raw, "version")?;
    let download_url = json_str(raw, "url").unwrap_or_default();
    Some(UpdateInfo {
        version,
        notes: json_str(raw, "notes").unwrap_or_default(),
        download_url,
        mirrors: json_mirrors(raw),
        runtime_patch: json_patch_at(raw, "runtime_patch"),
        model_pack: json_patch_at(raw, "model_pack"),
        model_patch: json_model_patch(raw),
    })
}

/// 解析可选的 `runtime_patch` 段。
///
/// 形状：
/// ```json
/// "runtime_patch": {
///   "version": "1.30.0",
///   "url": "https://.../ASMR-运行环境补丁_v1.30.0.exe",
///   "size_mb": 490,
///   "notes": "补上 Haas-ja 语音识别模型"
/// }
/// ```
/// 没有这一段（老清单）就返回 None，不报错。
fn json_patch_at(raw: &str, key: &str) -> Option<RuntimePatch> {
    let pat = format!("\"{key}\"");
    let i = raw.find(&pat)?;
    let rest = &raw[i..];
    let l = rest.find('{')?;
    let r = rest.find('}')?;
    if r <= l {
        return None;
    }
    let body = &rest[l..=r];

    let url = json_str(body, "url").unwrap_or_default();
    if url.trim().is_empty() {
        return None; // 没有地址等于没有补丁
    }
    let sha = json_str(body, "sha256").unwrap_or_default();
    Some(RuntimePatch {
        version: json_str(body, "version").unwrap_or_default(),
        url,
        size_mb: json_u32(body, "size_mb").unwrap_or(0),
        notes: json_str(body, "notes").unwrap_or_default(),
        sha256: if sha.trim().is_empty() { None } else { Some(sha) },
    })
}

/// 解析 `model_patch` 段（v1.5.2 起的模型增量补丁）。
///
/// 形状：
/// ```json
/// "model_patch": {
///   "version": "1.5.2",
///   "from_version": "1.5.1",
///   "from_hash": "6a2fa800...",
///   "to_hash": "1234abcd...",
///   "url": "https://.../model_patch_v151_to_v152.vcdiff",
///   "size": 747602171,
///   "sha256": "...",
///   "notes": "..."
/// }
/// ```
/// `from_hash` / `to_hash` 缺一个就整段作废 —— 没有 base 绑定关系的补丁
/// 是危险的（历史上换过 base model，错用会得到垃圾文件）。
fn json_model_patch(raw: &str) -> Option<crate::model_patch::ModelPatch> {
    let pat = "\"model_patch\"";
    let i = raw.find(pat)?;
    let rest = &raw[i..];
    let l = rest.find('{')?;
    let r = rest.find('}')?;
    if r <= l {
        return None;
    }
    let body = &rest[l..=r];

    let url = json_str(body, "url").unwrap_or_default();
    let from_hash = json_str(body, "from_hash").unwrap_or_default();
    let to_hash = json_str(body, "to_hash").unwrap_or_default();
    if url.trim().is_empty() || from_hash.trim().is_empty() || to_hash.trim().is_empty() {
        return None;
    }
    Some(crate::model_patch::ModelPatch {
        version: json_str(body, "version").unwrap_or_default(),
        from_hash,
        to_hash,
        url,
        size: json_u64(body, "size").unwrap_or(0),
        sha256: json_str(body, "sha256").unwrap_or_default(),
        notes: json_str(body, "notes").unwrap_or_default(),
    })
}

/// 取一个 u64 型字段
fn json_u64(raw: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\"");
    let i = raw.find(&pat)?;
    let rest = &raw[i + pat.len()..];
    let colon = rest.find(':')?;
    let tail = rest[colon + 1..].trim_start();
    let num: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    num.parse().ok()
}

/// 取一个整数型字段（`"size_mb": 490` 这种，不带引号）
fn json_u32(raw: &str, key: &str) -> Option<u32> {
    let pat = format!("\"{key}\"");
    let i = raw.find(&pat)?;
    let rest = &raw[i + pat.len()..];
    let colon = rest.find(':')?;
    let tail = rest[colon + 1..].trim_start();
    let num: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    num.parse().ok()
}

/// 用系统自带工具把 URL 内容读成字符串。
///
/// `curl.exe` 是 Windows 10 1803+ 的标准组件；老系统上退回 PowerShell。
fn http_get_text(url: &str, timeout_secs: u64) -> Result<String, String> {
    // ① curl.exe
    if let Ok(out) = Command::new("curl.exe")
        .args([
            "-sS",
            "-L",
            "--max-time",
            &timeout_secs.to_string(),
            "-H",
            "Cache-Control: no-cache",
            url,
        ])
        .stdin(Stdio::null())
        .no_window()
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).to_string();
            if !s.trim().is_empty() {
                return Ok(s);
            }
            return Err("服务器返回空内容".into());
        }
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if !err.is_empty() {
            return Err(format!("curl 失败：{}", err));
        }
    }

    // ② PowerShell 兜底
    let ps = format!(
        "$ProgressPreference='SilentlyContinue';\
         try{{ $r=Invoke-WebRequest -Uri '{}' -UseBasicParsing -TimeoutSec {};\
         [Console]::OutputEncoding=[Text.Encoding]::UTF8; $r.Content }}catch{{ exit 1 }}",
        url.replace('\'', "''"),
        timeout_secs
    );
    match Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps])
        .stdin(Stdio::null())
        .no_window()
        .output()
    {
        Ok(o) if o.status.success() => {
            let s = String::from_utf8_lossy(&o.stdout).to_string();
            if s.trim().is_empty() {
                Err("下载内容为空".into())
            } else {
                Ok(s)
            }
        }
        Ok(_) => Err("网络请求失败（curl 与 PowerShell 都没拿到内容）".into()),
        Err(e) => Err(format!("无法启动下载工具：{}", e)),
    }
}

/// 同步检查更新。**必须放在后台线程里调用**。
pub fn check_blocking(current: &str, timeout_secs: u64) -> Result<Option<UpdateInfo>, String> {
    // 允许用环境变量临时指向别处：本地自测（file:// 也行）、
    // 或者用户自己搭了镜像想换源，都不用重新编译。
    let url = std::env::var("ASMR_UPDATE_URL").unwrap_or_else(|_| VERSION_URL.to_string());
    let raw = http_get_text(&url, timeout_secs)?;
    let info = parse_manifest(&raw).ok_or_else(|| "版本清单格式不对（缺 version 字段）".to_string())?;
    if info.is_newer_than(current) {
        Ok(Some(info))
    } else {
        Ok(None)
    }
}

/// 启动后台检查，返回接收端。UI 每帧 try_recv 一次即可。
pub fn check_async(current: String) -> Receiver<Result<Option<UpdateInfo>, String>> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        // 稍微等一下：启动瞬间正在读配置/枚举设备，别抢带宽
        std::thread::sleep(Duration::from_secs(2));
        let _ = tx.send(check_blocking(&current, 12));
    });
    rx
}

/// 下载进度回调：已下载字节、总字节（总长未知时 None）
pub type ProgressFn<'a> = &'a mut dyn FnMut(u64, Option<u64>);

/// 下载安装包到 `dest`。**后台线程调用**。
///
/// 直接调 `curl.exe -o`，它能显示总长度，失败信息也清楚；
/// 没有 curl 时退回 PowerShell。
/// 从主 URL 派生候选下载地址。**主站优先，国内加速镜像兜底。**
///
/// 为什么需要它：`version.json` 里的 `url` 只能写一个地址。实测
/// `ghproxy.net` 会下到 1.3 MB 就断流、`gh.llkk.cc` 直接超时，
/// 单点一挂所有人就升不了级（1.40.0 就撞过这个）。
///
/// 派生规则：URL 里只要含 `https://github.com/`，就把这一段抠出来，
/// 依次拼上各个加速前缀；最后再把直连 GitHub 放进去兜底
/// （国内直连慢，但不是不能连，总比全失败强）。
/// 不是 GitHub 的地址（网盘、自建服务器）不做派生，原样返回。
fn candidate_urls(primary: &str) -> Vec<String> {
    let primary = primary.trim();
    if primary.is_empty() {
        return Vec::new();
    }
    let raw = match primary.find("https://github.com/") {
        Some(i) => &primary[i..],
        None => primary,
    };
    let mut out = vec![primary.to_string()];
    if raw.starts_with("https://github.com/") {
        for host in [
            "https://gh-proxy.com/",
            "https://ghfast.top/",
            "https://ghproxy.net/",
        ] {
            let u = format!("{host}{raw}");
            if !out.iter().any(|x| x == &u) {
                out.push(u);
            }
        }
        if !out.iter().any(|x| x == raw) {
            out.push(raw.to_string());
        }
    }
    out
}

/// 取 URL 里的主机名，只用于错误信息（让用户知道是哪个源挂了）
fn host_of(url: &str) -> String {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    rest.split('/').next().unwrap_or(rest).to_string()
}

/// 单源下载。`total` 是 HEAD 拿到的长度，拿不到就传 None（不做长度校验）。
fn download_one(
    url: &str,
    dest: &Path,
    total: Option<u64>,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
    cancel: &dyn Fn() -> bool,
) -> Result<(), String> {
    // ★ 断点续传：上次没下完的接着下。
    //   3.4 GB 的模型包走代理要几十分钟，断一次从头再来代价太大。
    //   同一个文件在所有镜像上的字节完全相同，所以换源也能接着前面的偏移下。
    let have = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    let resume = have > 0;

    // ★ 超时策略改了：原来写死 --max-time 600（10 分钟），
    //   1 MB/s 下 3.4 GB 要 57 分钟，必然被判超时。
    //   现在只在「速度长期过低」时放弃，总时长放到 2 小时兜底。
    let mut cmd = Command::new("curl.exe");
    cmd.arg("-sS")
        .arg("-L")
        .arg("--fail")
        .arg("--speed-limit")
        .arg("51200")
        .arg("--speed-time")
        .arg("60")
        .arg("--max-time")
        .arg("7200");
    if resume {
        cmd.arg("-C").arg("-");
    }
    cmd.arg("-o")
        .arg(dest)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .no_window();
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动 curl 失败：{}", e))?;

    // 轮询文件体积喂进度条
    loop {
        if cancel() {
            let _ = child.kill();
            let _ = std::fs::remove_file(dest);
            return Err("已取消".into());
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                if !st.success() {
                    let mut buf = String::new();
                    if let Some(mut e) = child.stderr.take() {
                        let _ = e.read_to_string(&mut buf);
                    }
                    // curl 退出码 33 = 服务端不支持 Range，残片没法用，删掉重来；
                    // 其它情况（断流、超时）保留残片，下一轮换源接着下。
                    let code = st.code().unwrap_or(0);
                    if code == 33 || !resume {
                        let _ = std::fs::remove_file(dest);
                    }
                    let msg = buf.trim();
                    return Err(if msg.is_empty() {
                        "下载失败".into()
                    } else {
                        format!("下载失败：{}", msg)
                    });
                }
                break;
            }
            Ok(None) => {
                let cur = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
                on_progress(cur, total);
                std::thread::sleep(Duration::from_millis(200));
            }
            Err(e) => return Err(format!("等待下载进程失败：{}", e)),
        }
    }

    let size = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    if size < 1024 {
        let _ = std::fs::remove_file(dest);
        return Err("下载下来的文件太小，可能不是安装包".into());
    }
    // 长度不符也是失败：镜像中途断流时 curl 的退出码是 0，不作这个校验
    // 会得到一个「能装但装一半」的坏包（ghproxy.net 实测断在 1.3 MB）。
    if let Some(t) = total {
        if t > 1024 && size != t {
            let _ = std::fs::remove_file(dest);
            return Err(format!("只下到 {size} / {t} 字节，连接中断"));
        }
    }
    on_progress(size, Some(size));
    Ok(())
}

/// 下载安装包到 `dest`。**后台线程调用**。
///
/// 依次尝试 `candidate_urls()` 派生出来的地址，任一成功即返回；
/// 全部失败时把所有源的错误拼在一起返回，方便判断是「全挂了」还是「有源能通但文件不对」。
pub fn download_blocking(
    url: &str,
    dest: &Path,
    mut on_progress: impl FnMut(u64, Option<u64>),
    cancel: &dyn Fn() -> bool,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::remove_file(dest);

    let cands = candidate_urls(url);
    if cands.is_empty() {
        return Err("没有可用的下载地址".into());
    }

    let mut errs: Vec<String> = Vec::new();
    for u in cands.iter() {
        if cancel() {
            return Err("已取消".into());
        }
        let total = http_head_length(u).ok();
        match download_one(u, dest, total, &mut on_progress, cancel) {
            Ok(()) => return Ok(()),
            Err(e) => {
                if e == "已取消" {
                    let _ = std::fs::remove_file(dest);
                    return Err(e);
                }
                errs.push(format!("{}：{}", host_of(u), e));
            }
        }
    }
    let _ = std::fs::remove_file(dest);
    Err(format!(
        "下载失败，已试过 {} 个源。{}",
        cands.len(),
        errs.join("；")
    ))
}

/// 从主地址推导出模型包的全部分卷地址。
///
/// 模型包 3.14 GB，GitHub Release 单文件上限 2 GB，所以用 Inno 的
/// `DiskSpanning` 切成 1.5 GB 一卷：`ASMR-ModelPack_v1.5.exe` 加
/// `ASMR-ModelPack_v1.5-1.bin` … `-3.bin`。
/// 分卷地址就是主地址把结尾的 `.exe` 换成 `-N.bin`，N 从 1 开始。
///
/// 返回 `(主文件名去掉扩展名, [卷地址...])`；调用方按顺序下完再拼接。
fn model_parts(url: &str) -> (String, Vec<String>) {
    let base = url.trim_end_matches(".exe");
    let stem = base
        .rsplit('/')
        .next()
        .unwrap_or("ASMR-ModelPack")
        .to_string();
    // 分卷数在清单里不给 —— 靠「一直试到 404」太浪费，
    // 这里按体积估：3.14 GB / 1.5 GB = 3 卷。多试一次 -4.bin 做兜底。
    let mut parts = Vec::new();
    for i in 1..=6 {
        parts.push(format!("{base}-{i}.bin"));
    }
    (stem, parts)
}

/// 下载分卷模型包并拼接成一个完整的安装程序。
///
/// `url` 是主分卷（`…_v1.5.exe`）的地址，各镜像前缀会被逐个尝试；
/// 因为每个分卷在各镜像上的字节完全相同，换源也能接着已下的偏移续传。
///
/// 拼接产物写到 `dest`（`…_v1.5.exe`），中间的分卷留在同目录 `dest.parts\`。
pub fn download_split(
    url: &str,
    dest: &Path,
    mut on_progress: impl FnMut(u64, Option<u64>),
    cancel: &dyn Fn() -> bool,
) -> Result<(), String> {
    let dir = dest.parent().ok_or("模型包路径异常")?;
    let _ = std::fs::create_dir_all(dir);
    let parts_dir = dir.join("model_parts");
    let _ = std::fs::create_dir_all(&parts_dir);

    // ① 主分卷（.exe）
    download_blocking(
        url,
        &parts_dir.join("00.exe"),
        |c, t| on_progress(c, t),
        cancel,
    )?;

    // ② 各 .bin 分卷。下不到就说明没有更多卷了，正常收尾。
    let (_stem, part_urls) = model_parts(url);
    let mut got: Vec<std::path::PathBuf> = vec![parts_dir.join("00.exe")];
    for (i, purl) in part_urls.iter().enumerate() {
        if cancel() {
            return Err("已取消".into());
        }
        let p = parts_dir.join(format!("{:02}.bin", i + 1));
        // 探测这一卷在不在：用 HEAD 拿长度，拿不到就当作没有更多卷。
        let cands = candidate_urls(purl);
        let mut ok = false;
        for u in cands.iter() {
            match http_head_length(u) {
                Ok(n) if n > 1024 => {
                    download_blocking(u, &p, |c, t| on_progress(c, t), cancel)?;
                    ok = true;
                    break;
                }
                _ => continue,
            }
        }
        if !ok {
            break; // 这一卷不存在，说明分卷到头了
        }
        got.push(p);
    }

    // ③ 按顺序拼成一个文件
    {
        use std::io::{Read, Write};
        let mut out = std::fs::File::create(dest)
            .map_err(|e| format!("创建模型包文件失败：{e}"))?;
        for p in got.iter() {
            let mut f = std::fs::File::open(p)
                .map_err(|e| format!("打开分卷 {} 失败：{e}", p.display()))?;
            std::io::copy(&mut f, &mut out)
                .map_err(|e| format!("拼接分卷失败：{e}"))?;
        }
        let _ = out.flush();
    }

    let size = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    if size < 1024 * 1024 {
        return Err(format!("拼接后的模型包只有 {size} 字节，明显不对"));
    }
    on_progress(size, Some(size));
    let _ = std::fs::remove_dir_all(&parts_dir);
    Ok(())
}

/// 只取 Content-Length，拿不到就算了（进度条退化成「已下载 xx MB」）
fn http_head_length(url: &str) -> Result<u64, String> {
    let out = Command::new("curl.exe")
        .args(["-sSI", "-L", "--max-time", "10", url])
        .stdin(Stdio::null())
        .no_window()
        .output()
        .map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let l = line.to_ascii_lowercase();
        if let Some(rest) = l.strip_prefix("content-length:") {
            if let Ok(n) = rest.trim().parse::<u64>() {
                return Ok(n);
            }
        }
    }
    Err("没有 Content-Length".into())
}

/// 用默认浏览器打开网址（下载页 / 网盘镜像都走这个）
pub fn open_url(url: &str) {
    // cmd /c start 同样会闪一个控制台窗口，这里也压掉。
    // 注意：压的是【cmd 自己】的窗口，浏览器照常正常弹出。
    let _ = Command::new("cmd")
        .args(["/c", "start", "", url])
        .stdin(Stdio::null())
        .no_window()
        .spawn();
}

/// 运行下好的安装包（Inno Setup，`/SILENT` 静默安装、装完自动启动新版本）
pub fn run_installer(path: &Path) -> Result<(), String> {
    Command::new(path)
        .args(["/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"])
        .stdin(Stdio::null())
        .no_window()
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("无法启动安装程序：{}", e))
}

/// 下载目录：`<工作目录>/_更新`
pub fn download_dir(data_dir: &str) -> PathBuf {
    Path::new(data_dir).join("_更新")
}

// ─────────────────────── 环境包补丁：本地缺不缺 ───────────────────────

/// 判断本地是否【缺少】Haas-ja 语音识别模型。
///
/// 用途：决定要不要在「发现新版本」弹窗里额外提示装环境包补丁。
///
/// 为什么要检测而不是单纯按版本号判断：
///   · 全新安装的用户拿到的环境包【已经带】这个模型，不该再被提示装补丁
///   · 老用户升级主程序后环境里没有它，才需要提示
///   只看版本号会把前者也骚扰一遍。
///
/// 判定标准：`model\Haas-ja-v1.0\` 下五个文件齐全才算有。
/// 少任何一个都算缺（残缺的模型加载会失败，等于没有）。
pub fn needs_runtime_patch(work_dir: &str) -> bool {
    const FILES: [&str; 5] = [
        "encoder.quantized.onnx",
        "encoder.data",
        "decoder.onnx",
        "joiner.onnx",
        "tokens.txt",
    ];
    let dir = Path::new(work_dir).join("model").join("Haas-ja-v1.0");
    if !dir.is_dir() {
        return true;
    }
    !FILES.iter().all(|f| dir.join(f).is_file())
}

/// 本地有没有 v1.5 的新翻译模型（Gemma-4-E2B 微调版）。
///
/// 用途：决定「立即更新」要不要连模型包一起下。
/// 全新安装环境包的用户本地已经有它，不该再下一次 3.4 GB。
pub fn has_new_model(work_dir: &str) -> bool {
    Path::new(work_dir)
        .join("model")
        .join("gemma-4-E2B-asmr-Q4_K_M.gguf")
        .is_file()
}

/// 生成「装主程序 → 装模型包 → 打开程序」的批处理，并把它独立启动。
///
/// ★ 为什么要绕一层 .bat：
///   主程序安装包带 `/CLOSEAPPLICATIONS`，会先把我们这个进程杀掉；
///   杀掉之后 Rust 里后面的代码一行都不会执行 —— 模型包就永远装不上。
///   把三步写进一个独立批处理交给 cmd 接管，我们的进程怎么退都不影响它。
///
/// 顺序不能反：先装主程序（此时旧 Hy-MT2 还在，回退链仍能跑），
/// 再装模型包（它才删旧模型、删旧 LoRA）。
pub fn run_update_chain(
    main_setup: &Path,
    model_setup: Option<&Path>,
    app_exe: &Path,
) -> Result<(), String> {
    let dir = main_setup.parent().ok_or("安装包路径异常")?;
    let bat = dir.join("apply_update.bat");
    let q = |p: &Path| format!("\"{}\"", p.display());
    let mut s = String::from("@echo off\r\n");
    s.push_str("timeout /t 2 /nobreak >nul\r\n");
    s.push_str(&format!(
        "start /wait \"\" {} /SILENT /CLOSEAPPLICATIONS\r\n",
        q(main_setup)
    ));
    if let Some(m) = model_setup {
        s.push_str(&format!(
            "start /wait \"\" {} /SILENT /CLOSEAPPLICATIONS\r\n",
            q(m)
        ));
    }
    s.push_str(&format!("start \"\" {}\r\n", q(app_exe)));
    s.push_str("del \"%~f0\"\r\n");
    std::fs::write(&bat, s).map_err(|e| format!("写更新脚本失败：{e}"))?;
    Command::new("cmd")
        .args(["/c", "start", "", "/b"])
        .arg(&bat)
        .stdin(Stdio::null())
        .no_window()
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("启动更新脚本失败：{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_ordering() {
        assert_eq!(version_cmp("1.27.4", "1.27.3"), std::cmp::Ordering::Greater);
        assert_eq!(version_cmp("1.28", "1.27.9"), std::cmp::Ordering::Greater);
        assert_eq!(version_cmp("1.27", "1.27.0"), std::cmp::Ordering::Equal);
        assert_eq!(version_cmp("v1.27.4", "1.27.4"), std::cmp::Ordering::Equal);
        assert_eq!(version_cmp("1.26", "1.27"), std::cmp::Ordering::Less);
    }

    /// ★ 1.40.x 是「1.4」那一代：必须让 1.5 被判成更新，否则老用户永远升不上来。
    #[test]
    fn legacy_140_family_compares_as_14() {
        assert_eq!(version_cmp("1.5", "1.40.8"), std::cmp::Ordering::Greater);
        assert_eq!(version_cmp("1.40.8", "1.5"), std::cmp::Ordering::Less);
        assert_eq!(version_cmp("1.5", "1.5"), std::cmp::Ordering::Equal);
        assert_eq!(version_cmp("1.40.8", "1.40.7"), std::cmp::Ordering::Greater);
        assert_eq!(version_cmp("1.6", "1.5"), std::cmp::Ordering::Greater);
        // 发布期临时号：version.json 写 1.41 是为了让老客户端认得出更新，
        // 新版必须把它读回「1.4 族」，否则 1.5 用户会一直被告知有 v1.41。
        assert_eq!(version_cmp("1.41", "1.5"), std::cmp::Ordering::Less);
        // 1.41 归一成 [1,4]，比 1.40.8 的 [1,4,8] 少一段（补 0 后 0 < 8），
        // 所以装了 1.41 的用户不会被反向提示「有 1.40.8 的更新」。
        assert_eq!(version_cmp("1.41", "1.40.8"), std::cmp::Ordering::Less);
        // "1.5x" 归一成 "1.5.x"
        assert_eq!(version_cmp("1.51", "1.5.1"), std::cmp::Ordering::Equal);
        assert_eq!(version_cmp("1.51", "1.5"), std::cmp::Ordering::Greater);
        assert_eq!(version_cmp("1.52", "1.5.1"), std::cmp::Ordering::Greater);
        assert_eq!(version_cmp("1.42", "1.5"), std::cmp::Ordering::Less);
    }

    /// 服务器版本比本地旧时不能弹更新窗（本机 1.5 + 服务器 1.40.8 曾弹过降级提示）。
    #[test]
    fn no_downgrade_prompt() {
        let a = parse_manifest(r#"{ "version": "1.40.8", "url": "https://e.com/a.exe" }"#).unwrap();
        assert!(!a.is_newer_than("1.5"), "服务器更旧时不该提示");
        let b = parse_manifest(r#"{ "version": "1.5", "url": "https://e.com/a.exe" }"#).unwrap();
        assert!(b.is_newer_than("1.40.8"), "1.5 必须被老版本认成更新");
        assert!(!b.is_newer_than("1.5"), "同版本不该提示");
    }

    #[test]
    fn manifest_parse() {
        let raw = r##"{
          "version": "1.28",
          "url": "https://example.com/a.exe",
          "notes": "修复了若干问题\n第二行",
          "mirrors": [
            {"name": "百度网盘", "url": "https://pan.baidu.com/s/abc"},
            {"name": "夸克网盘", "url": "https://pan.quark.cn/s/def"}
          ]
        }"##;
        let info = parse_manifest(raw).expect("应能解析");
        assert_eq!(info.version, "1.28");
        assert_eq!(info.download_url, "https://example.com/a.exe");
        assert!(info.notes.contains("第二行"));
        assert_eq!(info.mirrors.len(), 2);
        assert_eq!(info.mirrors[0].0, "百度网盘");
        assert!(info.is_newer_than("1.27.4"));
        assert!(!info.is_newer_than("1.28"));
        // 老清单没有 runtime_patch 段，不该报错，也不该有补丁
        assert!(info.runtime_patch.is_none());
    }

    /// 模型包分卷地址要从主地址推出来：`x.exe` → `x-1.bin`、`x-2.bin`…
    #[test]
    fn model_parts_derive_bins() {
        let (stem, parts) = model_parts(
            "https://gh-proxy.com/https://github.com/T2887/asmr-translator/releases/download/v1.5/ASMR-ModelPack_v1.5.exe",
        );
        assert_eq!(stem, "ASMR-ModelPack_v1.5");
        assert_eq!(parts.len(), 6);
        assert!(parts[0].ends_with("ASMR-ModelPack_v1.5-1.bin"));
        assert!(parts[0].starts_with("https://gh-proxy.com/https://github.com/"));
    }

    /// 带 runtime_patch 的新清单要能解析出补丁信息。
    #[test]
    fn manifest_parse_runtime_patch() {
        let raw = r##"{
          "version": "1.30.0",
          "url": "https://example.com/main.exe",
          "notes": "换了识别引擎",
          "mirrors": [],
          "runtime_patch": {
            "version": "1.30.0",
            "url": "https://example.com/patch.exe",
            "size_mb": 490,
            "notes": "补上 Haas-ja 模型"
          }
        }"##;
        let info = parse_manifest(raw).expect("应能解析");
        let p = info.runtime_patch.expect("应该有补丁段");
        assert_eq!(p.version, "1.30.0");
        assert_eq!(p.url, "https://example.com/patch.exe");
        assert_eq!(p.size_mb, 490);
        assert!(p.notes.contains("Haas-ja"));
    }

    /// 补丁段里没有 url 等于没有补丁 —— 不能因为字段残缺就弹个装不成的窗。
    #[test]
    fn runtime_patch_without_url_is_ignored() {
        let raw = r##"{
          "version": "1.30.0",
          "url": "https://example.com/main.exe",
          "runtime_patch": { "version": "1.30.0", "size_mb": 490 }
        }"##;
        let info = parse_manifest(raw).expect("应能解析");
        assert!(info.runtime_patch.is_none(), "没有 url 就不该算补丁");
    }

    /// needs_runtime_patch：模型文件齐全才算有，缺一个都算缺。
    #[test]
    fn runtime_patch_detection() {
        let root = std::env::temp_dir().join("asmr_patch_detect_test");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let root_s = root.to_string_lossy().to_string();

        // ① 目录都不存在 → 缺
        assert!(needs_runtime_patch(&root_s), "没有 model 目录应判缺");

        // ② 建目录但文件不全 → 仍缺
        let d = root.join("model").join("Haas-ja-v1.0");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("encoder.quantized.onnx"), b"x").unwrap();
        assert!(needs_runtime_patch(&root_s), "只有部分文件应判缺");

        // ③ 五个文件齐全 → 不缺
        for f in ["encoder.data", "decoder.onnx", "joiner.onnx", "tokens.txt"] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(!needs_runtime_patch(&root_s), "文件齐全应判不缺");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// 用仓库里真实的 version.json 验证解析 —— 保证补丁段能被读到。
    #[test]
    fn real_version_json_has_patch() {
        // 从 _proto_egui/target/release/ 往上找到仓库根
        let mut p = std::env::current_dir().unwrap();
        for _ in 0..6 {
            let cand = p.join("version.json");
            if cand.is_file() {
                let raw = std::fs::read_to_string(&cand).unwrap();
                let info = parse_manifest(&raw).expect("真实清单应能解析");
                println!("版本 = {}", info.version);
                let patch = info.runtime_patch.expect("真实清单里应该有补丁段");
                println!("补丁 = v{} ({} MB)", patch.version, patch.size_mb);
                assert!(patch.size_mb > 0);
                assert!(!patch.url.is_empty());
                return;
            }
            if !p.pop() {
                break;
            }
        }
        panic!("找不到 version.json");
    }

}
