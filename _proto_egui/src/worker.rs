//! worker.rs —— 在后台线程跑真实流水线，用 channel 把事件送回界面。
//!
//! 为什么这样写：WinUI 版（app/src/ui.rs）用的是 reactor 的
//! `spawn_background`，每个阶段结束回一条 Msg、由 update 驱动下一阶段。
//! egui 是即时模式，天然适合「后台推事件 + 每帧收事件」，所以这里用一个
//! 普通线程 + `std::sync::mpsc`，逻辑顺序和 ui.rs 保持一致：
//!
//!   prepare（写 _input.txt）→ 第1..4步 → tidy（字幕整理）→ finalize（改名归位）
//!   → purge（清中间产物）→ 下一个文件
//!
//! 停止 = `CancellationToken::cancel()` + `backend::kill_current()`（强杀子进程树）。
//! 暂停 = `backend::suspend_current()` / `resume_current()`（挂起/恢复进程）。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::backend;
use crate::cancel::CancellationToken;
use crate::config;
use crate::pipeline::{self, RunMode, StageResult};
use crate::srt;

/// 后台线程 → 界面的事件
pub enum Ev {
    Log(String),
    StageStart(usize),
    /// frac = tqdm 进度 0.0~1.0；eta = 脚本自己报的剩余秒数（0 = 没有）
    Tick {
        frac: f64,
        eta: f64,
        latest: String,
        /// ★ v1.30.3：运行时状态行（模型 tok/s · CPU 占用核数 · 实时频率）
        stat: String,
        /// ★ v1.30.3：段进度（识别/翻译 已处理/总数 · 段每分 · 剩余分）
        segs: String,
    },
    StageDone {
        stage: usize,
        code: i32,
        secs: f64,
    },
    Preview(Vec<String>),
    /// ★ v1.30.3：设备测速结果。
    /// (prefer, cpu_ms, vulkan_ms, need_prompt, advice)
    ///   prefer      = "cpu" / "vulkan" / ""
    ///   need_prompt = 是否值得弹窗问用户（只有差距明显时才建议打扰）
    Bench {
        prefer: String,
        cpu_ms: f64,
        vulkan_ms: f64,
        need_prompt: bool,
        advice: String,
    },
    FileStart {
        idx: usize,
        total: usize,
        name: String,
    },
    FileDone {
        idx: usize,
    },
    /// 这个文件没跑完就让整个批次中止了（某一步退出码非 0，或用户点了停止）。
    ///
    /// 为什么单独一个事件、而不是复用 FileDone：界面上「完成 ✓（绿）」和
    /// 「失败（红）」是两回事。以前失败时只 break、什么也不发，那一行就
    /// 永久停在「处理中」—— 用户明明已经终止了任务，界面还写着处理中。
    FileAborted {
        idx: usize,
        /// true = 用户主动停止；false = 脚本报错中止
        cancelled: bool,
    },
    AllDone,
}

pub struct Worker {
    pub cancel: CancellationToken,
    pub rx: Receiver<Ev>,
}

/// `jobs` 里是 `(在界面文件列表里的下标, 完整路径)` —— 下标要带过来，
/// 因为「已有字幕、被跳过」的文件不在 jobs 里，不能按顺序号反推。
pub fn spawn(
    jobs: Vec<(usize, String)>,
    mode: RunMode,
    copy_to_video: bool,
    out_dir: String,
    // 收尾时要产出哪种字幕文件（SRT / ASS / 两个都要）
    sub_fmt: srt::SubFmt,
    // 是否把字幕作为软字幕封装进原视频（v1.29）
    embed_soft: bool,
) -> Worker {
    let (tx, rx) = channel::<Ev>();
    let cancel = CancellationToken::new();
    let token = cancel.clone();
    thread::spawn(move || {
        run_all(tx, token, jobs, mode, copy_to_video, out_dir, sub_fmt, embed_soft);
    });
    Worker { cancel, rx }
}

fn log(tx: &Sender<Ev>, s: impl Into<String>) {
    let _ = tx.send(Ev::Log(s.into()));
}

fn logs(tx: &Sender<Ev>, v: Vec<String>) {
    for l in v {
        let _ = tx.send(Ev::Log(l));
    }
}

fn run_all(
    tx: Sender<Ev>,
    token: CancellationToken,
    jobs: Vec<(usize, String)>,
    mode: RunMode,
    copy_to_video: bool,
    out_dir: String,
    sub_fmt: srt::SubFmt,
    embed_soft: bool,
) {
    let total = jobs.len();
    let n_stages = pipeline::stages(mode).len();

    for (ord, (idx, file)) in jobs.iter().enumerate() {
        let idx = *idx;
        if token.is_cancelled() {
            break;
        }
        let name = std::path::Path::new(file)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| file.clone());

        let _ = tx.send(Ev::FileStart {
            idx,
            total,
            name: name.clone(),
        });
        log(
            &tx,
            format!("--- 准备文件（{}/{}）: {name} ---", ord + 1, total),
        );

        match pipeline::prepare_0pre_cancellable(&[file.clone()], &|| token.is_cancelled()) {
            Ok((_n, lines)) => logs(&tx, lines),
            Err(e) => {
                // ★ v1.40.9（选项 B）：准备阶段失败也只跳过这个文件。
                //   原来 break 会让整批停在第一个坏文件上。
                log(&tx, format!("[失败] 准备阶段出错：{e}，跳过这个文件，继续下一个"));
                let _ = tx.send(Ev::FileAborted {
                    idx,
                    cancelled: token.is_cancelled(),
                });
                continue;
            }
        }

        // 本文件这次处理的起点：产物兜底时用它区分「本次新产出的字幕」
        // 和「上一轮残留的旧字幕」（否则真失败会被误判成成功）。
        let file_start = std::time::SystemTime::now();

        // 阶段间共享的实时通道（和 ui.rs 里那套一模一样）
        let live: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
        let ready = Arc::new(AtomicBool::new(false));
        let frac: Arc<Mutex<f64>> = Arc::new(Mutex::new(0.0));
        let eta: Arc<Mutex<f64>> = Arc::new(Mutex::new(0.0));
        let sub_end: Arc<Mutex<f64>> = Arc::new(Mutex::new(0.0));
        // ★ v1.30.3：设备测速结果槽
        let bench: Arc<Mutex<Option<(String, f64, f64, bool, String)>>> =
            Arc::new(Mutex::new(None));
        // ★ v1.30.3：运行时状态行（模型 tok/s · CPU · 频率）
        let stat: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
        // ★ v1.30.3：段进度（独立通道，避免被高频字幕行覆盖）
        let segs: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));

        let mut failed = false;
        // ★ v1.40.9：本文件是否失败（区分「这个文件失败」和「整批要停」）。
        let mut file_failed = false;
        for stage in 1..=n_stages {
            if token.is_cancelled() {
                break;
            }
            let title = pipeline::stages(mode)[stage - 1].2;
            let _ = tx.send(Ev::StageStart(stage));
            log(&tx, format!("--- {title} ---"));

            // 每阶段开跑前清空测速槽，避免上一阶段的结果误触发弹窗
            if let Ok(mut b) = bench.lock() {
                *b = None;
            }

            let t0 = Instant::now();
            let res = run_one_stage(
                mode,
                stage,
                token.clone(),
                Arc::clone(&live),
                Arc::clone(&ready),
                Arc::clone(&frac),
                Arc::clone(&eta),
                Arc::clone(&sub_end),
                Arc::clone(&bench),
                Arc::clone(&stat),
                Arc::clone(&segs),
                &tx,
            );
            let secs = t0.elapsed().as_secs_f64();

            // ★ 阶段结束后检查测速结果，转成 UI 事件
            if let Ok(b) = bench.lock() {
                if let Some((prefer, cpu_ms, vk_ms, need, advice)) = b.clone() {
                    let _ = tx.send(Ev::Bench {
                        prefer,
                        cpu_ms,
                        vulkan_ms: vk_ms,
                        need_prompt: need,
                        advice,
                    });
                }
            }
            // ★ v1.30.3：段进度/状态行在阶段结束时也补发一次 ——
            //   阶段中途 Tick 已经实时发过，这里避免最后一条丢失。
            {
                let sg = segs.lock().map(|s| s.clone()).unwrap_or_default();
                let st = stat.lock().map(|s| s.clone()).unwrap_or_default();
                let _ = tx.send(Ev::Tick {
                    frac: frac.lock().map(|x| *x).unwrap_or(0.0),
                    eta: 0.0,
                    latest: String::new(),
                    stat: st,
                    segs: sg,
                });
            }

            let r: StageResult = match res {
                Some(r) => r,
                None => {
                    log(&tx, "[失败] 阶段线程异常退出");
                    failed = true;
                    break;
                }
            };

            // 阶段输出里带字幕行 → 抽出来进预览区（正则来自 config）。
            // 不限定阶段号：全量模式字幕在第 4 步，兼容模式在第 3 步。
            {
                let mut hit = Vec::new();
                for l in &r.lines {
                    // ★ v1.30.9：清空哨兵（Python 定稿前打的 `__PF_CLEAR__`）。
                    //   fmt_sub 只认「[a -> b]: 文本」，放它原样过去，
                    //   main.rs 收到就清空预览、再收后面重排好的那批。
                    if l.trim() == "__PF_CLEAR__" {
                        hit.push("__PF_CLEAR__".to_string());
                        continue;
                    }
                    if let Some(s) = fmt_sub(l) {
                        hit.push(s);
                    }
                }
                if !hit.is_empty() {
                    log(&tx, format!("[预览] 本步解析出 {} 条字幕", hit.len()));
                    let _ = tx.send(Ev::Preview(hit));
                }
            }

            logs(&tx, r.lines);
            let _ = tx.send(Ev::StageDone {
                stage,
                code: r.code,
                secs,
            });

            if r.code != 0 {
                // 【产物兜底】最后一个阶段正常写完字幕、却在进程退出时崩掉
                // （实测 0xC0000409 = -1073740791，torch/ctranslate2 的析构里）。
                // 字幕已经是好的，按失败处理会让用户白等十几分钟还拿不到字幕，
                // 所以这里先看 3asr 有没有产物：有就继续走 tidy + finalize。
                // 不限制阶段号：兼容模式出字幕的是第 3 步（翻译），
                // 全量/精简是第 4 步（识别），只靠时间戳判定更通用。
                if pipeline::has_any_subtitle_for(&file, file_start) {
                    log(
                        &tx,
                        format!(
                            "[警告] 第{stage}步退出码 = {}（进程收尾时崩溃），但字幕已生成，继续整理归位",
                            r.code
                        ),
                    );
                } else {
                    // ★ v1.40.9（用户拍板选项 B）：单个文件失败【不再中止整批】。
                    //
                    //   原来这里是 `failed = true; break;`，等于一个文件出问题
                    //   就把剩下几十个全停掉。实测 m28070：80 个文件排到第 32 个，
                    //   那个片子 VAD 只圈出 2.3 秒语音，第 3 步分离崩了
                    //   （audio_separator 不接受比 chunk 短的音频），
                    //   于是后面 48 个文件一个都没跑，「队列处理结束」直接收摊。
                    //   用户明确要求：单文件失败跳过，继续跑下一个。
                    //
                    //   现在改成：记一条明确的失败日志，标记这个文件失败，
                    //   结束【当前文件】的阶段循环（continue 'file），
                    //   外层继续处理队列里的下一个。
                    //   整批仍然会因为【用户点停止】而中断（下面 token 判断）。
                    log(
                        &tx,
                        format!("[失败] 第{stage}步退出码 = {}，跳过这个文件，继续下一个", r.code),
                    );
                    file_failed = true;
                    break;
                }
            }
            // 换阶段：清掉上一阶段残留
            if let Ok(mut f) = frac.lock() {
                *f = 0.0;
            }
            if let Ok(mut l) = live.lock() {
                l.clear();
            }
            ready.store(false, Ordering::Relaxed);
        }

        if failed || file_failed || token.is_cancelled() {
            let _ = pipeline::purge_process_files(true);
            // 告诉界面这一行结束了（失败 / 被停止）—— 否则它会一直停在
            // 「处理中」，用户看到的就是「明明终止了还写着处理中」。
            let _ = tx.send(Ev::FileAborted {
                idx,
                cancelled: token.is_cancelled(),
            });
            // ★ v1.40.9：单个文件失败【继续下一个】，只有「整批要停」
            //   （failed，即用户在别处要求中止）或被取消时才跳出队列循环。
            if file_failed && !failed && !token.is_cancelled() {
                continue;
            }
            break;
        }

        // 四个阶段跑完 → 字幕整理（纯 Rust）→ 收尾改名归位
        log(&tx, "=== 本文件四个阶段完成，开始整理字幕 ===");
        logs(&tx, pipeline::tidy_subtitles());
        log(&tx, "=== 开始整理字幕 ===");
        logs(
            &tx,
            pipeline::finalize_subtitles_opt(
                &[file.clone()],
                copy_to_video,
                &out_dir,
                sub_fmt,
                embed_soft,
            ),
        );
        // ★ v1.30.7：这里【不再】清理中间产物。
        //
        //   原来是「每个文件跑完就 purge」，理由是「磁盘上永远只有一个
        //   文件的中间产物」。但 `2vad\<stem>.json` 是校对界面「识别原文」
        //   列的唯一来源 —— 跑完就清，用户点「✎ 校对字幕」就只剩中文列
        //   （实测反馈就是这个症状）。
        //
        //   现在的语义（用户拍板）：
        //     正常跑完 → 不清，留给校对用
        //     失败/被停止 → 立刻清（见上面那个 failed 分支，没字幕可校对）
        //     下一轮点「开始处理」→ 清上一轮（main.rs 的 start() 里）
        //
        //   这样磁盘上最多留最后一批的中间产物，不会越积越多。
        //
        // ★ v1.40.8：但「一批」如果是 80 个文件、进程不重启，start() 只跑一次，
        //   1audio 就会按「约 1.2 GB × 文件数」累积（D 盘 49 GB，40 个文件就满，
        //   之后全线报磁盘不足）。所以这里补一次只清 1audio 的清理：
        //     purge_process_files(false) —— include_pre=false，0pre 里用户手动
        //     放的素材不动；2vad 里的 json 也不动（校对界面的「识别原文」列要靠它）。
        //   1audio 的那条 vocal wav 校对用不上（原始音频在用户自己的视频里）。
        let _ = pipeline::purge_process_files(false);
        let _ = tx.send(Ev::FileDone { idx });
    }

    let _ = tx.send(Ev::AllDone);
}

/// 一行输出如果是字幕行（`[起] -> [止]: 文本`），格式化成预览区要显示的样子。
fn fmt_sub(l: &str) -> Option<String> {
    let re = config::translation_re();
    let c = re.captures(l)?;
    let s = c.get(1).map(|m| m.as_str()).unwrap_or("?");
    let e = c.get(2).map(|m| m.as_str()).unwrap_or("?");
    let t = c.get(3).map(|m| m.as_str().trim()).unwrap_or("");
    Some(format!("[{s}s → {e}s]  {t}"))
}

/// 跑一个阶段，同时每 250ms 把实时进度/最新行推给界面。
///
/// 为什么开子线程：`pipeline::run_stage` 是阻塞的（要等子进程结束），
/// 而实时进度（tqdm 的 frac、最新一行输出）放在共享变量里 ——
/// 只有从外面轮询才拿得到。
#[allow(clippy::too_many_arguments)]
fn run_one_stage(
    mode: RunMode,
    stage: usize,
    token: CancellationToken,
    live: Arc<Mutex<String>>,
    ready: Arc<AtomicBool>,
    frac: Arc<Mutex<f64>>,
    eta: Arc<Mutex<f64>>,
    sub_end: Arc<Mutex<f64>>,
    bench: Arc<Mutex<Option<(String, f64, f64, bool, String)>>>,
    stat: Arc<Mutex<String>>,
    segs: Arc<Mutex<String>>,
    tx: &Sender<Ev>,
) -> Option<StageResult> {
    let slot: Arc<Mutex<Option<StageResult>>> = Arc::new(Mutex::new(None));
    let slot2 = Arc::clone(&slot);

    // 这些 Arc 主循环还要继续读（轮询进度），所以进线程前先 clone 一份
    let (live_t, ready_t, frac_t, eta_t, sub_end_t, bench_t, stat_t, segs_t) = (
        Arc::clone(&live),
        Arc::clone(&ready),
        Arc::clone(&frac),
        Arc::clone(&eta),
        Arc::clone(&sub_end),
        Arc::clone(&bench),
        Arc::clone(&stat),
        Arc::clone(&segs),
    );

    let h = thread::spawn(move || {
        let out = pipeline::run_stage(
            mode, stage, token, live_t, ready_t, frac_t, eta_t, sub_end_t,
            bench_t, stat_t, segs_t,
        );
        if let Ok(mut s) = slot2.lock() {
            *s = Some(out);
        }
    });

    let mut last_seen = String::new();
    // ★ v1.30.3：测速结果要【边跑边发】，不能等阶段结束 ——
    //   翻译阶段一跑三十多分钟，等结束时才弹窗等于永远看不到。
    //   这里在 Tick 轮询里检查 bench 槽，一有结果立刻转成事件。
    let mut bench_sent = false;
    loop {
        let done = slot.lock().map(|s| s.is_some()).unwrap_or(true);
        if done {
            break;
        }
        if !bench_sent {
            if let Ok(b) = bench.lock() {
                if let Some((prefer, cpu_ms, vk_ms, need, advice)) = b.clone() {
                    let _ = tx.send(Ev::Bench {
                        prefer,
                        cpu_ms,
                        vulkan_ms: vk_ms,
                        need_prompt: need,
                        advice,
                    });
                    bench_sent = true;
                }
            }
        }
        let fv = frac.lock().map(|x| *x).unwrap_or(0.0);
        let ev = eta.lock().map(|x| *x).unwrap_or(0.0);
        let lv = live.lock().map(|x| x.clone()).unwrap_or_default();
        // 实时字幕：字幕行一出现就推给预览区（不等阶段跑完）
        if lv != last_seen {
            if let Some(s) = fmt_sub(&lv) {
                let _ = tx.send(Ev::Preview(vec![s]));
            }
            last_seen = lv.clone();
        }
        // ★ v1.30.3：把运行时状态（模型 tok/s · CPU · 频率）随 Tick 一起送，
        //   和进度同频刷新。空串表示"还没有状态数据"，界面保持上次显示。
        let st = stat.lock().map(|s| s.clone()).unwrap_or_default();
        let sg = segs.lock().map(|s| s.clone()).unwrap_or_default();
        let _ = tx.send(Ev::Tick {
            frac: fv,
            eta: ev,
            latest: lv,
            stat: st,
            segs: sg,
        });
        thread::sleep(Duration::from_millis(250));
    }

    let _ = h.join();
    slot.lock().ok().and_then(|mut s| s.take())
}

/// 强杀当前子进程（界面「停止」按钮用）。
pub fn kill() -> bool {
    backend::kill_current()
}

/// 暂停 / 恢复（挂起整个进程树）。
pub fn suspend() -> bool {
    backend::suspend_current()
}

pub fn resume() -> bool {
    backend::resume_current()
}
