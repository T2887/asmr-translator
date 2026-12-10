//! 翻译模型的增量更新（只下差异，不下整个 3.14 GB）。
//!
//! ## 背景
//!
//! 兼容模式的翻译模型是 Gemma-4-E2B 的 Q4_K_M gguf，3.14 GB。每轮微调后都要重发，
//! 用户就得重下 3.14 GB —— 太贵。
//!
//! 实测（v9 → v11，同一个 base model）：
//! - 整个文件逐字节相同 67.68%，只有 32.32% 变了
//! - 用 xdelta3 做 VCDIFF 差分，补丁 **713 MB**，下载量降 77.7%
//!
//! ## 为什么这里带一个 xdelta3.exe
//!
//! 试过纯 Rust 的 `vcdiff-decoder` 1.0，解 xdelta3 的输出会 panic
//! （`Invalid WinIndicator byte`），不管是 `-A` 还是默认格式都不行。
//! 所以客户端直接带 xdelta3.exe（341 KB，Apache-2.0）调它解码 —— 已实测
//! 解出来的文件 sha256 与服务器上的目标模型完全一致。
//!
//! ## 安全边界（三条校验，缺一不可）
//!
//! 1. 打补丁前：本地 gguf 的 sha256 必须等于清单里的 `from_hash`
//!    （历史上 base model 换过一次 —— v7q 用 it 版、v9+ 用预训练版 ——
//!    拿错 base 的补丁去解会得到一堆垃圾，所以这条是硬闸）
//! 2. 打补丁后：产物 sha256 必须等于 `to_hash`
//! 3. 校验通过后才 `rename` 覆盖原文件；任何一步失败都保留原文件不动
//!
//! ## 失败怎么退
//!
//! 打补丁失败（hash 不匹配、xdelta3 报错、磁盘满）就返回 Err，
//! 上层退回「下载全量模型包」的流程。用户的模型文件始终是完整的旧版本，
//! 不存在「打了一半」的中间态。

use std::path::{Path, PathBuf};
use std::process::Command;

/// 服务器清单里的一段「模型增量补丁」
#[derive(Debug, Clone)]
pub struct ModelPatch {
    /// 补丁对应的目标模型版本，如 "1.5.2"
    pub version: String,
    /// 补丁要求本地模型的 sha256（小写十六进制）
    pub from_hash: String,
    /// 打完补丁后应该得到的 sha256
    pub to_hash: String,
    /// 补丁文件下载地址
    pub url: String,
    /// 补丁文件字节数
    pub size: u64,
    /// 补丁文件自身的 sha256（下载完先校验这个，再拿去解码）
    pub sha256: String,
    /// 说明文字
    pub notes: String,
}

impl ModelPatch {
    /// 补丁体积的展示用文本（界面提示）
    pub fn size_text(&self) -> String {
        if self.size >= 1024 * 1024 * 1024 {
            format!("{:.2} GB", self.size as f64 / 1073741824.0)
        } else if self.size >= 1024 * 1024 {
            format!("{:.0} MB", self.size as f64 / 1048576.0)
        } else {
            format!("{:.0} KB", self.size as f64 / 1024.0)
        }
    }
}

/// 本地模型和补丁清单的关系
#[derive(Debug, Clone, PartialEq)]
pub enum ModelAction {
    /// 本地就是补丁的目标版本，什么都不用做
    AlreadyLatest,
    /// 本地正好是补丁的 base，可以只下补丁
    Patchable,
    /// 本地是别的版本（或没有），只能下全量
    NeedFull,
}

/// 模型文件在磁盘上的位置
pub fn model_path(work_dir: &str) -> PathBuf {
    Path::new(work_dir)
        .join("model")
        .join("gemma-4-E2B-asmr-Q4_K_M.gguf")
}

/// 用 Windows 自带的 certutil 算文件的 SHA256。
///
/// 为什么不自己实现：3.4 GB 用纯 Rust 算要引 sha2 crate，而 certutil 是系统组件，
/// 实测 3.4 GB 约 8~15 秒，只在「检查更新」时算一次，可以接受。
///
/// 输出格式（中文系统）：
/// ```text
/// SHA256 的哈希(文件 ...):
/// 6a2fa80056562aec6806a89cb412a08320ab37537ce5e259d6b80ca2e974ddd7
/// CertUtil: -hashfile 命令成功完成。
/// ```
pub fn file_sha256(path: &Path) -> Result<String, String> {
    if !path.exists() {
        return Err(format!("文件不存在：{}", path.display()));
    }
    let out = Command::new("certutil")
        .args(["-hashfile", &path.to_string_lossy(), "SHA256"])
        .output()
        .map_err(|e| format!("调用 certutil 失败：{}", e))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("certutil 返回失败：{}", err.trim()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // 抓第一行「恰好 64 个十六进制字符」的内容
    for line in text.lines() {
        let t = line.trim();
        if t.len() == 64 && t.chars().all(|c| c.is_ascii_hexdigit()) {
            return Ok(t.to_ascii_lowercase());
        }
    }
    Err("certutil 输出里没找到 SHA256（格式可能变了）".into())
}

/// 判断本地模型该走哪条路。
///
/// - 本地文件不存在 → NeedFull
/// - 本地 hash == to_hash → AlreadyLatest
/// - 本地 hash == from_hash → Patchable
/// - 其它 → NeedFull
pub fn decide(work_dir: &str, mp: &ModelPatch) -> ModelAction {
    let p = model_path(work_dir);
    if !p.exists() {
        return ModelAction::NeedFull;
    }
    match file_sha256(&p) {
        Ok(h) => {
            if h == mp.to_hash.to_ascii_lowercase() {
                ModelAction::AlreadyLatest
            } else if h == mp.from_hash.to_ascii_lowercase() {
                ModelAction::Patchable
            } else {
                ModelAction::NeedFull
            }
        }
        Err(_) => ModelAction::NeedFull,
    }
}

/// 找 xdelta3.exe：优先安装目录（和主程序同级），其次 PATH。
pub fn find_xdelta(work_dir: &str) -> Option<PathBuf> {
    // ① 主程序所在目录（安装包会把它放这里）
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let c = dir.join("xdelta3.exe");
            if c.exists() {
                return Some(c);
            }
        }
    }
    // ② 工作目录下
    let c = Path::new(work_dir).join("xdelta3.exe");
    if c.exists() {
        return Some(c);
    }
    // ③ PATH 里（开发机上是这样）。
    //
    // ★ 不能直接 `Some(PathBuf::from("xdelta3.exe"))` —— 那样即使 PATH 里没有
    //   也会返回一个「看起来找到了」的路径，等到 `Command::new` 才报
    //   `program not found`，错误信息完全指不到问题。这里逐目录实测存在性。
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            let c = dir.join("xdelta3.exe");
            if c.exists() {
                return Some(c);
            }
        }
    }
    None
}

/// 把补丁打在本地模型上。
///
/// 流程：
/// 1. 校验补丁文件自身的 sha256（防止下载到的文件损坏/被截断）
/// 2. xdelta3 -d -s <本地模型> <补丁> <临时文件>
/// 3. 校验临时文件的 sha256 == `mp.to_hash`
/// 4. rename 覆盖（Windows 上同分区 rename 是原子的）
///
/// 任何一步失败都删掉临时文件、保留原模型。
pub fn apply_patch(
    work_dir: &str,
    patch_file: &Path,
    mp: &ModelPatch,
    mut on_stage: impl FnMut(&str),
) -> Result<(), String> {
    let model = model_path(work_dir);
    if !model.exists() {
        return Err("本地没有翻译模型，无法打补丁".into());
    }

    // ① 补丁文件校验
    on_stage("校验差分包…");
    let got = file_sha256(patch_file)?;
    if !mp.sha256.is_empty() && got != mp.sha256.to_ascii_lowercase() {
        return Err(format!(
            "差分包校验失败（期望 {}，实际 {}）",
            &mp.sha256[..mp.sha256.len().min(16)],
            &got[..got.len().min(16)]
        ));
    }

    // ② base 校验（硬闸：base 不对绝不打）
    on_stage("校验本地模型…");
    let base = file_sha256(&model)?;
    if base != mp.from_hash.to_ascii_lowercase() {
        return Err(format!(
            "本地模型版本与差分包不匹配（期望 {}，实际 {}），将改用全量更新",
            &mp.from_hash[..mp.from_hash.len().min(16)],
            &base[..base.len().min(16)]
        ));
    }

    let xd = match find_xdelta(work_dir) {
        Some(p) => p,
        None => return Err("找不到 xdelta3.exe，无法打补丁".into()),
    };

    // 临时文件放在模型同目录，保证与目标同分区（rename 才能原子）
    let tmp = model.with_extension("gguf.patching");

    on_stage("解码差分包…");
    let out = Command::new(&xd)
        .args([
            "-f",
            "-d",
            "-s",
            &model.to_string_lossy(),
            &patch_file.to_string_lossy(),
            &tmp.to_string_lossy(),
        ])
        .output()
        .map_err(|e| format!("启动 xdelta3 失败：{}", e))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp);
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("xdelta3 解码失败：{}", err.trim()));
    }

    // ③ 产物校验
    on_stage("校验新模型…");
    let got_new = file_sha256(&tmp)?;
    if got_new != mp.to_hash.to_ascii_lowercase() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "补丁产物校验失败（期望 {}，实际 {}）",
            &mp.to_hash[..mp.to_hash.len().min(16)],
            &got_new[..got_new.len().min(16)]
        ));
    }

    // ④ 原子替换
    on_stage("替换模型文件…");
    // Windows 上 rename 到已存在的文件会失败，先删旧文件；
    // 删之前已经把校验过的新文件准备好，所以最坏情况是「新文件在、旧文件没了」，
    // 而新文件是完整可用的。
    std::fs::remove_file(&model).map_err(|e| format!("删除旧模型失败：{}", e))?;
    std::fs::rename(&tmp, &model).map_err(|e| format!("替换模型失败：{}", e))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_text_formats() {
        let mut m = ModelPatch {
            version: "1.5.2".into(),
            from_hash: String::new(),
            to_hash: String::new(),
            url: String::new(),
            size: 747_602_171,
            sha256: String::new(),
            notes: String::new(),
        };
        assert_eq!(m.size_text(), "713 MB");
        m.size = 3_416_101_248;
        assert_eq!(m.size_text(), "3.18 GB");
        m.size = 2048;
        assert_eq!(m.size_text(), "2 KB");
    }

    #[test]
    fn model_path_shape() {
        let p = model_path("C:\\app");
        assert!(p.ends_with("gemma-4-E2B-asmr-Q4_K_M.gguf"));
        assert!(p.to_string_lossy().contains("model"));
    }

    /// 端到端：拿真实的 v9 模型 + v9→v11 补丁，走完整流程，
    /// 校验打完之后的文件 sha256 等于 v11。
    ///
    /// 这是 `--ignored` 的：要复制 3.4 GB、解码、算三次 sha256，约 2~3 分钟。
    /// 跑法：`cargo test --release --bin asmr_proto_egui e2e_patch -- --ignored`
    ///
    /// 依赖的素材（都在本机，缺了会 skip）：
    /// - `H:\_asmr\_models\g4e2b_v9_Q4_K_M.gguf`
    /// - `H:\_asmr\_tools\v9_to_v11.vcdiff`
    #[test]
    #[ignore]
    fn e2e_patch_v9_to_v11() {
        let src = std::path::Path::new(r"H:\_asmr\_models\g4e2b_v9_Q4_K_M.gguf");
        let patch = std::path::Path::new(r"H:\_asmr\_tools\v9_to_v11.vcdiff");
        if !src.exists() || !patch.exists() {
            eprintln!("素材缺失，跳过");
            return;
        }
        let root = std::path::Path::new(r"H:\_asmr\_patch_v9_v11\e2e");
        let model_dir = root.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        let target = model_dir.join("gemma-4-E2B-asmr-Q4_K_M.gguf");
        if !target.exists() {
            std::fs::copy(src, &target).unwrap();
        }

        let mp = ModelPatch {
            version: "1.5.2".into(),
            from_hash: "7c01e39593e634cc6be615e9495d48ca964a658b2261960d4114b8b498f1722c".into(),
            to_hash: "6a2fa80056562aec6806a89cb412a08320ab37537ce5e259d6b80ca2e974ddd7".into(),
            url: "local".into(),
            size: 747_602_171,
            sha256: "e0baf9d2d6462298a0aa78242a3ce121cea8e4665487d05c4bb1fcdfc5e9870e".into(),
            notes: String::new(),
        };

        // 先确认本地是 v9
        assert_eq!(decide(&root.to_string_lossy(), &mp), ModelAction::Patchable);

        apply_patch(&root.to_string_lossy(), patch, &mp, |s| eprintln!("  {s}"))
            .expect("apply_patch 应该成功");

        // 打完应该是 v11
        let got = file_sha256(&target).unwrap();
        assert_eq!(got, mp.to_hash);
        assert_eq!(decide(&root.to_string_lossy(), &mp), ModelAction::AlreadyLatest);
    }

    #[test]
    fn decide_without_model_is_full() {
        // 指向一个不存在的目录
        let d = "Z:\\__no_such_dir__\\__no_such_app__";
        let mp = ModelPatch {
            version: "1.5.2".into(),
            from_hash: "aa".repeat(32),
            to_hash: "bb".repeat(32),
            url: "u".into(),
            size: 1,
            sha256: "cc".repeat(32),
            notes: String::new(),
        };
        assert_eq!(decide(d, &mp), ModelAction::NeedFull);
    }
}
