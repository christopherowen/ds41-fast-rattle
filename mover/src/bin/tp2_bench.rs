//! Standalone live TP1–TP4 mover benchmark runner (targeted at live TP2 on Odin + Mimir).
//!
//! Coordinates the `cards::Order::{Open, Connect, Start}` RDMA handshake and lockstep prompt/decode
//! execution over a lightweight TCP control channel between rank 0 and peer ranks (`1..world_size`),
//! then measures exact greedy token generation, prefill tok/s, and decode tok/s.
//!
//! Example (TP2 on Odin rank 0 + Mimir rank 1):
//! ```text
//! # Odin (rank 0):
//! tp2_bench --rank 0 --world-size 2 --pack-dir ~/ds41-private-v019/pack \
//!   --control 0.0.0.0:29650 --verbs rocep1s0f0:3,roceP2p1s0f0:3 \
//!   --prefill-len 128 --decode-steps 64
//!
//! # Mimir (rank 1):
//! tp2_bench --rank 1 --world-size 2 --pack-dir ~/ds41-private-v019/pack \
//!   --control 10.88.111.16:29650 --verbs rocep1s0f0:3,roceP2p1s0f0:3 \
//!   --prefill-len 128 --decode-steps 64
//! ```

#[path = "tp2_bench/audit.rs"]
mod audit;
#[path = "tp2_bench/joint.rs"]
mod joint;
#[path = "tp2_bench/length.rs"]
mod length;
#[path = "tp2_bench/paired.rs"]
mod paired;
#[path = "tp2_bench/replay.rs"]
mod replay;
#[path = "tp2_bench/step.rs"]
mod step;
#[path = "tp2_bench/session.rs"]
mod session;
#[path = "tp2_bench/trace.rs"]
mod trace;
use step::{Phase, Proposal, Proposals, StepControl};
use mover::arguments::{connect_for_mode, parse_mode};
use mover::cards;
use mover::check;
use mover::drafter::{DraftCut, PldSpecController};
use mover::error::{Error, Result};
use mover::model::{LAYERS, PAGE, SOURCES, VOCABULARY, halves};
use mover::mover::Mover;
use mover::orders::{Answer, Asked, Branch, Cut, Drafting, Drafts, Order, Sample};
use mover::passes::PagedPrefill;
use mover::passes::paged_decode::{MAX_C1_TREE_ROWS, MAX_FAST_DECODE_ROWS, MAX_FAST_DECODE_SLOTS};
use mover::pipe::Obey;
use mover::work::{Copied, Kind, Rows, Tables, Work};
use mover_ring::link::Cards;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecMode {
    Hybrid,
    Dspark,
    Pld,
}

impl SpecMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "hybrid" => Ok(Self::Hybrid),
            "dspark" => Ok(Self::Dspark),
            "pld" => Ok(Self::Pld),
            other => Err(Error(format!("invalid --spec-mode {other:?} (expected hybrid|dspark|pld)"))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Dspark => "dspark",
            Self::Pld => "pld",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preset {
    None,
    Golden,
    Prose,
    Code,
    Mixed,
    Repeated,
}

impl Preset {
    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "none" => Ok(Self::None),
            "golden" => Ok(Self::Golden),
            "prose" => Ok(Self::Prose),
            "code" => Ok(Self::Code),
            "mixed" => Ok(Self::Mixed),
            "repeated" => Ok(Self::Repeated),
            other => Err(Error(format!(
                "invalid --preset {other:?} (expected none|golden|prose|code|mixed|repeated)"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Golden => "golden",
            Self::Prose => "prose",
            Self::Code => "code",
            Self::Mixed => "mixed",
            Self::Repeated => "repeated",
        }
    }
}

struct Args {
    rank: u32,
    world_size: u8,
    pack_dir: PathBuf,
    pack: Option<PathBuf>,
    control: String,
    verbs: String,
    quad_rail: bool,
    tp3_switched: bool,
    prefill_len: usize,
    decode_steps: usize,
    warmup_steps: usize,
    warmup_rounds: usize,
    warmup_decode_steps: usize,
    warmup_prompts: Option<Vec<Vec<u32>>>,
    eval_suite: bool,
    speedbench_30: bool,
    speedbench_eos: bool,
    prefill_suite: bool,
    speedbench_replay: Option<usize>,
    speedbench_prompts: Option<Vec<(String, Vec<u32>)>>,
    speedbench_session: Option<Vec<(String, Vec<u32>)>>,
    code_prompt_tokens: Option<Vec<u32>>,
    prose_prompt_tokens: Option<Vec<u32>>,
    concurrency: usize,
    preset: Preset,
    verify_golden: bool,
    verify_spec_vs_k0: bool,
    spec_k: u32,
    fixed_k: bool,
    spec_mode: SpecMode,
    no_dead_rows: bool,
    no_sam_chain: bool,
    no_corpus_sam: bool,
    no_early_stop_draft: bool,
    c1_tree: bool,
    dead_rows_p_cold: Option<u32>,
    max_rows: u32,
    pages: u32,
    slab: u32,
    cpu: Option<u32>,
    seed: u64,
    checks: bool,
    no_engram: bool,
    no_warm: bool,
    prompt_tokens: Option<Vec<u32>>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut rank: Option<u32> = None;
        let mut world_size: u8 = 2;
        let mut pack_dir: Option<PathBuf> = None;
        let mut pack: Option<PathBuf> = None;
        let mut control = String::from("0.0.0.0:29650");
        let mut verbs = String::from("rocep1s0f0:3,roceP2p1s0f0:3");
        let mut quad_rail = false;
        let mut tp3_switched = false;
        let mut prefill_len: usize = 128;
        let mut decode_steps: Option<usize> = None;
        let mut warmup_steps: usize = 0;
        let mut speedbench_warm = false;
        let mut warmup_rounds: Option<usize> = None;
        let mut warmup_decode_steps: usize = 64;
        let mut warmup_prompts: Option<Vec<Vec<u32>>> = None;
        let mut eval_suite = false;
        let mut speedbench_30 = false;
        let mut speedbench_eos = false;
        let mut prefill_suite = false;
        let mut speedbench_replay: Option<usize> = None;
        let mut speedbench_prompts: Option<Vec<(String, Vec<u32>)>> = None;
        let mut speedbench_session = None;
        let mut code_prompt_tokens: Option<Vec<u32>> = None;
        let mut prose_prompt_tokens: Option<Vec<u32>> = None;
        let mut concurrency: usize = 1;
        let mut preset = Preset::None;
        let mut verify_golden = false;
        let mut verify_spec_vs_k0 = false;
        let mut spec_k: Option<u32> = None;
        let mut fixed_k = false;
        let mut spec_mode = SpecMode::Hybrid;
        let mut no_dead_rows = false;
        let mut no_sam_chain = false;
        let mut no_corpus_sam = false;
        let mut no_early_stop_draft = false;
        let mut c1_tree = false;
        let mut dead_rows_p_cold: Option<u32> = None;
        let mut max_rows: Option<u32> = None;
        let mut pages: Option<u32> = None;
        let mut slab: u32 = 64;
        let mut cpu: Option<u32> = None;
        let mut seed: u64 = 42;
        let mut checks = false;
        let mut no_engram = false;
        let mut no_warm = false;
        let mut prompt_tokens: Option<Vec<u32>> = None;

        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            let next = |flag: &str, it: &mut std::iter::Skip<std::env::Args>| -> Result<String> {
                it.next().ok_or_else(|| Error(format!("missing value for {flag}")))
            };
            match arg.as_str() {
                "--rank" => rank = Some(parse_num("--rank", &next("--rank", &mut it)?)?),
                "--world-size" => world_size = parse_num("--world-size", &next("--world-size", &mut it)?)?,
                "--pack-dir" => pack_dir = Some(PathBuf::from(next("--pack-dir", &mut it)?)),
                "--pack" => pack = Some(PathBuf::from(next("--pack", &mut it)?)),
                "--control" => control = next("--control", &mut it)?,
                "--verbs" => verbs = next("--verbs", &mut it)?,
                "--quad-rail" => quad_rail = true,
                "--tp3-switched" => tp3_switched = true,
                "--prefill-len" => prefill_len = parse_num("--prefill-len", &next("--prefill-len", &mut it)?)?,
                "--decode-steps" => decode_steps = Some(parse_num("--decode-steps", &next("--decode-steps", &mut it)?)?),
                "--warmup-steps" => warmup_steps = parse_num("--warmup-steps", &next("--warmup-steps", &mut it)?)?,
                "--speedbench-warm" => speedbench_warm = true,
                "--warmup-rounds" => {
                    warmup_rounds = Some(parse_num("--warmup-rounds", &next("--warmup-rounds", &mut it)?)?)
                }
                "--warmup-decode-steps" => {
                    warmup_decode_steps = parse_num("--warmup-decode-steps", &next("--warmup-decode-steps", &mut it)?)?
                }
                "--warmup-prompts" => {
                    let path = next("--warmup-prompts", &mut it)?;
                    let raw = std::fs::read_to_string(&path)
                        .map_err(|e| Error(format!("failed to read --warmup-prompts {path}: {e}")))?;
                    warmup_prompts = Some(parse_prompt_lines("--warmup-prompts", &raw)?);
                }
                "--eval-suite" => eval_suite = true,
                "--speedbench-30" => speedbench_30 = true,
                "--speedbench-eos" => speedbench_eos = true,
                "--speedbench-session" => {
                    check!(speedbench_session.is_none(), "supply only one --speedbench-session file");
                    let file = next(&arg, &mut it)?;
                    let raw = std::fs::read_to_string(&file)
                        .map_err(|e| Error(format!("failed to read {arg} {file}: {e}")))?;
                    speedbench_session = Some(parse_labeled_prompt_lines(&arg, &raw)?);
                    speedbench_eos = true;
                }
                "--speedbench-replay" => speedbench_replay = Some(parse_num(&arg, &next(&arg, &mut it)?)?),
                "--speedbench-prompts" | "--prefill-prompts" => {
                    check!(speedbench_prompts.is_none(), "supply only one labeled prompt file");
                    prefill_suite = arg == "--prefill-prompts";
                    let path = next(&arg, &mut it)?;
                    let raw = std::fs::read_to_string(&path)
                        .map_err(|e| Error(format!("failed to read {arg} {path}: {e}")))?;
                    speedbench_prompts = Some(parse_labeled_prompt_lines(&arg, &raw)?);
                }
                "--code-prompt-file" => {
                    let path = next("--code-prompt-file", &mut it)?;
                    let raw = std::fs::read_to_string(&path)
                        .map_err(|e| Error(format!("failed to read --code-prompt-file {path}: {e}")))?;
                    code_prompt_tokens = Some(parse_token_list("--code-prompt-file", &raw)?);
                }
                "--prose-prompt-file" => {
                    let path = next("--prose-prompt-file", &mut it)?;
                    let raw = std::fs::read_to_string(&path)
                        .map_err(|e| Error(format!("failed to read --prose-prompt-file {path}: {e}")))?;
                    prose_prompt_tokens = Some(parse_token_list("--prose-prompt-file", &raw)?);
                }
                "--concurrency" => concurrency = parse_num("--concurrency", &next("--concurrency", &mut it)?)?,
                "--preset" => preset = Preset::parse(&next("--preset", &mut it)?)?,
                "--verify-golden" => verify_golden = true,
                "--verify-spec-vs-k0" => verify_spec_vs_k0 = true,
                "--spec-k" => spec_k = Some(parse_num("--spec-k", &next("--spec-k", &mut it)?)?),
                "--fixed-k" => fixed_k = true,
                "--spec-mode" => spec_mode = SpecMode::parse(&next("--spec-mode", &mut it)?)?,
                "--no-dead-rows" => no_dead_rows = true,
                "--no-sam-chain" => no_sam_chain = true,
                "--no-corpus-sam" => no_corpus_sam = true,
                "--no-early-stop-draft" => no_early_stop_draft = true,
                "--c1-tree" => c1_tree = true,
                "--dead-rows-p-cold" => {
                    dead_rows_p_cold = Some(parse_num("--dead-rows-p-cold", &next("--dead-rows-p-cold", &mut it)?)?)
                }
                "--max-rows" => max_rows = Some(parse_num("--max-rows", &next("--max-rows", &mut it)?)?),
                "--pages" => pages = Some(parse_num("--pages", &next("--pages", &mut it)?)?),
                "--slab" => slab = parse_num("--slab", &next("--slab", &mut it)?)?,
                "--cpu" => cpu = Some(parse_num("--cpu", &next("--cpu", &mut it)?)?),
                "--seed" => seed = parse_num("--seed", &next("--seed", &mut it)?)?,
                "--checks" => checks = true,
                "--no-engram" => no_engram = true,
                "--no-warm" => no_warm = true,
                "--prompt-tokens" => {
                    let raw = next("--prompt-tokens", &mut it)?;
                    prompt_tokens = Some(parse_token_list("--prompt-tokens", &raw)?);
                }
                "--prompt-file" => {
                    let path = next("--prompt-file", &mut it)?;
                    let raw = std::fs::read_to_string(&path)
                        .map_err(|e| Error(format!("failed to read --prompt-file {path}: {e}")))?;
                    prompt_tokens = Some(parse_token_list("--prompt-file", &raw)?);
                }
                "-h" | "--help" => {
                    eprintln!(
                        "usage: tp2_bench --rank R --pack-dir DIR [--world-size 2] [--control HOST:PORT] \
                         [--verbs DEV0:GID,DEV1:GID] [--prefill-len 128] [--decode-steps 64] [--warmup-steps 0] \
                         [--speedbench-warm] [--warmup-rounds N] [--warmup-decode-steps 64] [--warmup-prompts PATH] \
                         [--speedbench-30] [--speedbench-eos] [--speedbench-prompts PATH] [--speedbench-replay ZERO_BASED_INDEX] [--prefill-prompts PATH] \
                         [--eval-suite] [--code-prompt-file PATH] [--prose-prompt-file PATH] \
                         [--concurrency 1..8] [--preset none|golden|prose|code|mixed] \
                         [--spec-k 0..8] [--fixed-k] [--spec-mode hybrid|dspark|pld] [--no-dead-rows] [--no-sam-chain] [--no-corpus-sam] [--no-early-stop-draft] [--c1-tree] \
                         [--dead-rows-p-cold Q16] [--verify-golden] [--verify-spec-vs-k0] [--prompt-tokens IDS] \
                         [--prompt-file PATH] [--max-rows 4096] [--pages 512] [--slab 64] [--seed 42] \
                         [--checks] [--no-engram] [--no-warm]"
                    );
                    eprintln!("--speedbench-eos includes the first EOS in each Quick answer (default 159 decode steps after prefill). The golden check stays fixed.");
                    eprintln!("--speedbench-session PATH adds Quick probes, warmups, primes, EOS and sentinels. Engine timing only. Use tools/tp2_quick_session.py for PATH.");
                    std::process::exit(0);
                }
                other => return Err(Error(format!("unknown argument: {other}"))),
            }
        }

        let rank = rank.ok_or_else(|| Error::new("--rank is required"))?;
        let pack_dir = pack_dir.ok_or_else(|| Error::new("--pack-dir is required"))?;
        check!((1..=4).contains(&world_size), "--world-size must be 1..=4, got {world_size}");
        check!(rank < u32::from(world_size), "--rank {rank} out of range for world_size {world_size}");
        check!(
            (1..=MAX_FAST_DECODE_SLOTS).contains(&concurrency),
            "--concurrency must be 1..={MAX_FAST_DECODE_SLOTS}, got {concurrency}"
        );
        check!(
            !prefill_suite || (!speedbench_30 && !eval_suite && concurrency == 1),
            "--prefill-prompts runs single-stream requests separately from --speedbench-30 and --eval-suite"
        );
        // Omission selects the normal suite policy. Explicit zero builds an
        // independent greedy transcript for every measured prompt, leaving
        // the separate speculative golden sentinel at the end of the suite.
        let spec_k = spec_k.unwrap_or(if eval_suite || speedbench_30 { mover_exec::spec::MAX_SPEC_K } else { 0 });
        check!(spec_k <= 8, "--spec-k must be 0..=8, got {spec_k}");
        check!(
            !speedbench_eos || (speedbench_30 && !eval_suite),
            "--speedbench-eos requires --speedbench-30 without --eval-suite"
        );
        if let Some(index) = speedbench_replay {
            check!(
                speedbench_30 && !eval_suite && spec_k > 0,
                "--speedbench-replay requires --speedbench-30 and K>0 without --eval-suite"
            );
            let count = speedbench_prompts.as_ref().map_or(30, Vec::len);
            check!(index < count, "--speedbench-replay index {index} outside 0..{count}");
        }
        check!(prefill_len > 0, "--prefill-len must be > 0");
        let decode_steps = decode_steps.unwrap_or(match preset {
            _ if prefill_suite => 7,
            _ if speedbench_eos => 159,
            _ if eval_suite || speedbench_30 => 160,
            Preset::Prose | Preset::Code | Preset::Mixed => 160,
            Preset::None | Preset::Golden | Preset::Repeated => 64,
        });
        let warmup_rounds = warmup_rounds.unwrap_or_else(|| {
            if speedbench_warm || eval_suite {
                warmup_prompts.as_ref().map_or(4, Vec::len).max(1)
            } else if let Some(ref wp) = warmup_prompts {
                wp.len()
            } else {
                0
            }
        });
        if let Some(extra) = &speedbench_session {
            check!(
                world_size == 2 && concurrency == 1 && speedbench_30 && speedbench_replay.is_none()
                    && !eval_suite && !prefill_suite && decode_steps == 159 && warmup_rounds == 0
                    && warmup_steps == 0 && warmup_prompts.is_none() && !speedbench_warm,
                "--speedbench-session requires TP2 Quick at C=1 with 159 decode steps, no extra warmup or replay"
            );
            let prompts = speedbench_prompts.as_deref()
                .ok_or_else(|| Error::new("--speedbench-session needs --speedbench-prompts"))?;
            check!(session::valid_inputs(prompts, extra), "expected pinned Quick prompts and four labeled warmups");
        }
        // Size max_rows cleanly up to 16384 for single-chunk batched 4K/8K/16K prefill (and 2x16K at 32K),
        // matching Knapcio's `max_prefill_chunk = 16384`, unless explicitly overridden via `--max-rows`.
        let max_rows = max_rows.unwrap_or_else(|| (prefill_len.min(16384) as u32).max(4096));
        check!(max_rows >= 1, "--max-rows must be >= 1");
        let pages = pages.unwrap_or_else(|| 512u32.max((concurrency as u32) * 160));
        Ok(Self {
            rank,
            world_size,
            pack_dir,
            pack,
            control,
            verbs,
            quad_rail,
            tp3_switched,
            prefill_len,
            decode_steps,
            warmup_steps,
            warmup_rounds,
            warmup_decode_steps,
            warmup_prompts,
            eval_suite,
            speedbench_30,
            speedbench_eos,
            prefill_suite,
            speedbench_replay,
            speedbench_prompts,
            speedbench_session,
            code_prompt_tokens,
            prose_prompt_tokens,
            concurrency,
            preset,
            verify_golden,
            verify_spec_vs_k0,
            spec_k,
            fixed_k,
            spec_mode,
            no_dead_rows,
            no_sam_chain,
            no_corpus_sam,
            no_early_stop_draft,
            c1_tree,
            dead_rows_p_cold,
            max_rows,
            pages,
            slab,
            cpu,
            seed,
            checks,
            no_engram,
            no_warm,
            prompt_tokens,
        })
    }
}

fn parse_token_list(flag: &str, raw: &str) -> Result<Vec<u32>> {
    let mut toks = Vec::new();
    for part in raw.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()) {
        let tok: u32 = parse_num(flag, part)?;
        check!((tok as usize) < VOCABULARY, "token {tok} out of vocabulary");
        toks.push(tok);
    }
    check!(!toks.is_empty(), "{flag} cannot be empty");
    Ok(toks)
}

/// Parses labeled multi-prompt files (`category|tok1,tok2,...` or plain `tok1,tok2,...`, skipping `#` comments).
fn parse_labeled_prompt_lines(flag: &str, raw: &str) -> Result<Vec<(String, Vec<u32>)>> {
    const CATS: [&str; 4] = ["code", "prose", "structured", "qa"];
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (cat, body) = match trimmed.split_once('|') {
            Some((c, b)) => (c.trim().to_ascii_lowercase(), b.trim()),
            None => (CATS[out.len() % CATS.len()].to_string(), trimmed),
        };
        out.push((cat, parse_token_list(flag, body)?));
    }
    check!(!out.is_empty(), "{flag} contained no prompt lines");
    Ok(out)
}

fn parse_prompt_lines(flag: &str, raw: &str) -> Result<Vec<Vec<u32>>> {
    let mut prompts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        prompts.push(parse_token_list(flag, trimmed)?);
    }
    check!(!prompts.is_empty(), "{flag} contained no prompt lines");
    Ok(prompts)
}

fn warmup_prompt_for_round(args: &Args, round: usize) -> Vec<u32> {
    if let Some(custom) = &args.warmup_prompts {
        return custom[round % custom.len()].clone();
    }
    // Alternate realistic English prose & structured code prompts shifted distinctly per round so
    // `OffloadState` (`corouted-next` / LRU) warms across broad experts without duplicating the eval prompt.
    let len = args.prefill_len.clamp(64, 256);
    if round % 2 == 0 {
        prose_prompt(round + 17, len)
    } else {
        code_prompt(round + 17, args.seed.wrapping_add(0x51A7_u64 * (round as u64 + 1)), len)
    }
}

fn parse_num<T: std::str::FromStr>(flag: &str, raw: &str) -> Result<T> {
    raw.parse::<T>().map_err(|_| Error(format!("invalid integer for {flag}: {raw:?}")))
}

fn parse_verbs(spec: &str) -> Result<Cards> {
    let parts: Vec<&str> = spec.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    check!(parts.len() == 2, "--verbs must specify two comma-separated DEV:GID entries, got {spec:?}");
    let parse_one = |entry: &str| -> Result<(String, u8)> {
        let (dev, gid_str) =
            entry.rsplit_once(':').ok_or_else(|| Error(format!("verb entry {entry:?} must be DEV:GID")))?;
        let gid: u8 = gid_str.parse().map_err(|_| Error(format!("invalid GID in {entry:?}")))?;
        Ok((dev.to_owned(), gid))
    };
    let (dev0, gid0) = parse_one(parts[0])?;
    let (dev1, gid1) = parse_one(parts[1])?;
    check!(gid0 == gid1, "both rails must share the same GID index ({gid0} != {gid1})");
    Ok(Cards { gid: gid0, names: [dev0, dev1] })
}

fn write_words(stream: &mut TcpStream, words: &[u32]) -> Result<()> {
    let len = u32::try_from(words.len()).map_err(|_| Error::new("control frame too large"))?;
    // Coalesce 4-byte length prefix + payload into a single TCP write (1 segment under TCP_NODELAY).
    let mut bytes = Vec::with_capacity(4 + words.len() * 4);
    bytes.extend_from_slice(&len.to_le_bytes());
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    stream.write_all(&bytes).map_err(|e| Error(format!("tcp write frame failed: {e}")))?;
    Ok(())
}

fn read_words(stream: &mut TcpStream) -> Result<Vec<u32>> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|e| Error(format!("tcp read len failed: {e}")))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    let mut bytes = vec![0u8; len * 4];
    stream.read_exact(&mut bytes).map_err(|e| Error(format!("tcp read body failed: {e}")))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

enum Control {
    Solo,
    Leader(Vec<(u32, TcpStream)>),
    Follower(TcpStream),
}

impl Control {
    fn connect(rank: u32, world_size: u8, addr: &str) -> Result<Self> {
        if world_size == 1 {
            return Ok(Self::Solo);
        }
        if rank == 0 {
            let listener =
                TcpListener::bind(addr).map_err(|e| Error(format!("failed to bind --control {addr}: {e}")))?;
            eprintln!("[tp2_bench r0] listening on {addr} for {} peer(s)...", world_size - 1);
            let mut peers: Vec<(u32, TcpStream)> = Vec::with_capacity(usize::from(world_size - 1));
            for _ in 1..world_size {
                let (mut stream, peer_addr) =
                    listener.accept().map_err(|e| Error(format!("accept failed on {addr}: {e}")))?;
                let _ = stream.set_nodelay(true);
                let hello = read_words(&mut stream)?;
                check!(hello.len() == 1, "expected 1-word rank hello from {peer_addr}");
                let peer_rank = hello[0];
                check!(
                    peer_rank > 0 && peer_rank < u32::from(world_size),
                    "invalid peer rank {peer_rank} from {peer_addr}"
                );
                eprintln!("[tp2_bench r0] accepted rank {peer_rank} from {peer_addr}");
                peers.push((peer_rank, stream));
            }
            peers.sort_by_key(|(r, _)| *r);
            Ok(Self::Leader(peers))
        } else {
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                match TcpStream::connect(addr) {
                    Ok(mut stream) => {
                        let _ = stream.set_nodelay(true);
                        write_words(&mut stream, &[rank])?;
                        eprintln!("[tp2_bench r{rank}] connected to leader at {addr}");
                        return Ok(Self::Follower(stream));
                    }
                    Err(e) if Instant::now() < deadline => {
                        thread::sleep(Duration::from_millis(200));
                        let _ = e;
                    }
                    Err(e) => return Err(Error(format!("timed out connecting to --control {addr}: {e}"))),
                }
            }
        }
    }

    fn allgather_words(&mut self, rank: u32, world_size: u8, own: &[u32]) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::Solo => Ok(vec![own.to_vec()]),
            Self::Leader(peers) => {
                let mut all = vec![Vec::new(); usize::from(world_size)];
                all[0] = own.to_vec();
                for (peer_rank, stream) in peers.iter_mut() {
                    all[*peer_rank as usize] = read_words(stream)?;
                }
                let mut flat = Vec::new();
                for item in &all {
                    flat.push(item.len() as u32);
                    flat.extend_from_slice(item);
                }
                for (_, stream) in peers.iter_mut() {
                    write_words(stream, &flat)?;
                }
                Ok(all)
            }
            Self::Follower(stream) => {
                let _ = rank;
                write_words(stream, own)?;
                let flat = read_words(stream)?;
                let mut all = Vec::with_capacity(usize::from(world_size));
                let mut idx = 0;
                for _ in 0..world_size {
                    check!(idx < flat.len(), "truncated allgather frame");
                    let n = flat[idx] as usize;
                    idx += 1;
                    check!(idx + n <= flat.len(), "truncated allgather payload");
                    all.push(flat[idx..idx + n].to_vec());
                    idx += n;
                }
                Ok(all)
            }
        }
    }

    fn barrier(&mut self, tag: u32) -> Result<()> {
        match self {
            Self::Solo => Ok(()),
            Self::Leader(peers) => {
                for (peer_rank, stream) in peers.iter_mut() {
                    let got = read_words(stream)?;
                    check!(got == [tag], "barrier mismatch from rank {peer_rank}: expected {tag}, got {got:?}");
                }
                for (_, stream) in peers.iter_mut() {
                    write_words(stream, &[tag])?;
                }
                Ok(())
            }
            Self::Follower(stream) => {
                write_words(stream, &[tag])?;
                let got = read_words(stream)?;
                check!(got == [tag], "barrier mismatch from leader: expected {tag}, got {got:?}");
                Ok(())
            }
        }
    }

    fn broadcast_u32(&mut self, value: u32) -> Result<u32> {
        match self {
            Self::Solo => Ok(value),
            Self::Leader(peers) => {
                for (_, stream) in peers.iter_mut() {
                    write_words(stream, &[value])?;
                }
                Ok(value)
            }
            Self::Follower(stream) => {
                let got = read_words(stream)?;
                check!(got.len() == 1, "expected 1-word broadcast, got {:?}", got);
                Ok(got[0])
            }
        }
    }

    fn broadcast_words(&mut self, words: &[u32]) -> Result<Vec<u32>> {
        match self {
            Self::Solo => Ok(words.to_vec()),
            Self::Leader(peers) => {
                for (_, stream) in peers.iter_mut() {
                    write_words(stream, words)?;
                }
                Ok(words.to_vec())
            }
            Self::Follower(stream) => read_words(stream),
        }
    }
}

/// Shared physical KV page pool ensuring pairwise disjoint KV pages across concurrent slots `0..C`.
struct PagePool {
    next_page: u32,
    max_pages: u32,
}

impl PagePool {
    fn new(max_pages: u32) -> Self {
        Self { next_page: 0, max_pages }
    }

    fn ensure_for_tokens(&mut self, tables: &mut [Vec<u32>; 4], total_tokens: usize) -> Result<()> {
        for (source_idx, &layer) in SOURCES.iter().enumerate() {
            let entries = if halves(layer) { total_tokens.div_ceil(2) } else { total_tokens };
            let needed_pages = entries.div_ceil(PAGE).max(1);
            while tables[source_idx].len() < needed_pages {
                check!(self.next_page < self.max_pages, "out of KV pages (max {})", self.max_pages);
                tables[source_idx].push(self.next_page);
                self.next_page += 1;
            }
        }
        Ok(())
    }

    fn alloc_page(&mut self) -> Result<u32> {
        check!(self.next_page < self.max_pages, "out of KV pages (max {})", self.max_pages);
        let p = self.next_page;
        self.next_page += 1;
        Ok(p)
    }

    fn pages_used(&self) -> u32 {
        self.next_page
    }
}

/// Golden greedy full-Engram TP2 sequence for `"The capital of France is"`
/// (`[0, 671, 6102, 294, 8760, 344]`, verified live on Odin + Mimir at `cfecdf0d`):
/// `" Paris. In the course of history, the French capital has been the unique centre of the country's political, economic and cultural life for a long time. Paris is"`
const GOLDEN_FRANCE_PROMPT: [u32; 6] = [0, 671, 6102, 294, 8760, 344];
const GOLDEN_FRANCE_TOKENS: [u32; 33] = [
    11111, 16, 660, 270, 3584, 294, 3980, 14, 270, 7213, 6102, 769, 1047, 270, 5463, 14092, 294, 270, 3924, 734, 5218,
    14, 5389, 305, 7267, 1988, 362, 260, 1606, 1014, 16, 11111, 344,
];

/// Authentic English prose prompt built from verified DeepSeek-V4.1-Flash English tokens,
/// shifted cleanly per slot so multi-stream `C = 1..=8` runs distinct trajectories.
fn prose_prompt(slot: usize, target_len: usize) -> Vec<u32> {
    let mut base = Vec::with_capacity(GOLDEN_FRANCE_PROMPT.len() + GOLDEN_FRANCE_TOKENS.len());
    base.extend_from_slice(&GOLDEN_FRANCE_PROMPT);
    base.extend_from_slice(&GOLDEN_FRANCE_TOKENS);
    let len = target_len.max(16);
    let mut out = Vec::with_capacity(len);
    out.push(0); // BOS
    let offset = (slot * 5) % (base.len() - 1);
    for i in 1..len {
        out.push(base[1 + (offset + i) % (base.len() - 1)]);
    }
    out
}

/// Structured repetitive code-like prompt (high n-gram / structural predictability for T0 160-tok
/// code decode benchmarking when no external tokenized `--prompt-file` is supplied).
fn code_prompt(slot: usize, seed: u64, target_len: usize) -> Vec<u32> {
    let len = target_len.max(32);
    // Repeat a 16-token structured motif (valid safe vocab tokens) with per-slot variation so both
    // neural DSpark (5 <-> 7) and PLD copy-drafts exercise realistic structured code patterns.
    let motif = seeded_prompt(seed.wrapping_add(slot as u64 * 97 + 1337), 16);
    let mut out = Vec::with_capacity(len);
    out.push(0);
    for i in 1..len {
        out.push(motif[(i + slot) % motif.len()]);
    }
    out
}

/// Synthetic repeated benchmark prompt (`--preset repeated`, matching Knapcio `sparkDash`
/// repeated-text 8K/32K/64K/128K cold prefill benchmarks for apples-to-apples comparisons).
fn repeated_prompt(slot: usize, target_len: usize) -> Vec<u32> {
    let mut motif = Vec::with_capacity(32);
    motif.extend_from_slice(&GOLDEN_FRANCE_PROMPT[1..]);
    motif.extend_from_slice(&GOLDEN_FRANCE_TOKENS[..27]);
    let len = target_len.max(32);
    let mut out = Vec::with_capacity(len);
    out.push(0); // BOS
    let shift = (slot * 7) % motif.len();
    for i in 1..len {
        out.push(motif[(i + shift) % motif.len()]);
    }
    out
}

fn prompt_for_slot(args: &Args, slot: usize) -> Vec<u32> {
    if let Some(custom) = &args.prompt_tokens {
        if slot == 0 {
            return custom.clone();
        }
        // Rotate custom prompt slightly for sibling slots in C>1 so each slot is distinct.
        let mut p = custom.clone();
        if p.len() > 2 {
            let rot = (slot * 3) % (p.len() - 1);
            p[1..].rotate_left(rot);
        }
        return p;
    }
    match args.preset {
        Preset::Golden => GOLDEN_FRANCE_PROMPT.to_vec(),
        Preset::Prose => prose_prompt(slot, args.prefill_len),
        Preset::Code => code_prompt(slot, args.seed, args.prefill_len),
        Preset::Repeated => repeated_prompt(slot, args.prefill_len),
        Preset::Mixed => {
            if slot % 2 == 0 {
                prose_prompt(slot / 2, args.prefill_len)
            } else {
                code_prompt(slot / 2, args.seed, args.prefill_len)
            }
        }
        Preset::None => {
            if args.verify_golden && slot == 0 {
                GOLDEN_FRANCE_PROMPT.to_vec()
            } else {
                seeded_prompt(args.seed.wrapping_add(slot as u64 * 1009), args.prefill_len)
            }
        }
    }
}

struct SlotState {
    slot: u32,
    prompt: Vec<u32>,
    tables: [Vec<u32>; 4],
    cur_tok: u32,
    pos: u32,
    generated: Vec<u32>,
    emitted: usize,
    pld_ctrl: PldSpecController,
}

fn seeded_prompt(seed: u64, len: usize) -> Vec<u32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        // Safe mid-vocab token IDs away from special control IDs.
        out.push(1000 + (x as u32 % 28_000));
    }
    out
}

#[derive(Clone)]
struct EvalCase {
    role: session::Role,
    label: String,
    category: Option<String>,
    prompts: Vec<Vec<u32>>,
    decode_steps: usize,
    spec_k: u32,
    fixed_k: bool,
    verify_spec_vs_k0: bool,
    verify_golden: bool,
}

fn greedy_sample(seed: u64) -> Sample {
    Sample { seed, temperature: 0.0f32.to_bits(), top_p: 1.0f32.to_bits(), top_k: 1 }
}

fn load(args: &Args, cases: &[EvalCase]) -> Result<(Control, StepControl, Mover)> {
    let mode = parse_mode(Some(&args.world_size.to_string()), args.quad_rail, args.tp3_switched)?;
    let pack_path = args.pack.clone().unwrap_or_else(|| args.pack_dir.join(format!("rank{}.ds41", args.rank)));
    check!(pack_path.is_file(), "pack file not found: {}", pack_path.display());

    let engram = if args.no_engram || args.world_size == 1 {
        None
    } else {
        let hash = args.pack_dir.join("engram_hash_meta_1214.bin");
        check!(hash.is_file(), "engram hash file not found: {} (pass --no-engram to skip)", hash.display());
        Some([hash, args.pack_dir.clone()])
    };

    let mut ctrl = Control::connect(args.rank, args.world_size, &args.control)?;
    let step_control = StepControl::connect(&mut ctrl, args, cases)?;
    let connect = connect_for_mode(mode, engram);

    let t_load = Instant::now();
    eprintln!(
        "[tp2_bench r{}] loading {} (world_size={}, max_rows={}, pages={}, slab={})...",
        args.rank,
        pack_path.display(),
        args.world_size,
        args.max_rows,
        args.pages,
        args.slab
    );
    let order = Order::Load {
        rank: args.rank,
        rows: args.max_rows,
        pages: args.pages,
        slab: args.slab,
        checks: args.checks,
        pack: pack_path.to_string_lossy().into_owned(),
    };
    // The RDMA mesh is only opened after Load. Use the startup TCP
    // channel here even when decode control will later run on RoCE.
    let mut mover = if step_control.preclamp {
        Mover::load_tp2_with_caps(None, connect?, order, |caps| {
            ctrl.allgather_words(args.rank, args.world_size, caps)
        })?
    } else {
        let mut mover = Mover::new(None, connect);
        let ans = mover.obey(order)?;
        check!(ans == Answer::Done, "unexpected Load answer: {ans:?}");
        mover
    };
    eprintln!("[tp2_bench r{}] loaded in {:.2}s", args.rank, t_load.elapsed().as_secs_f64());

    if args.world_size > 1 {
        let cards = parse_verbs(&args.verbs)?;
        let opened = mover.meet(cards::Order::Open(cards))?;
        let own_offer = match opened {
            cards::Answer::Opened(_) => opened.words(),
            other => return Err(Error(format!("unexpected Open answer: {other:?}"))),
        };
        let all_offers = ctrl.allgather_words(args.rank, args.world_size, &own_offer)?;
        let flat_offers: Vec<u32> = all_offers.into_iter().flatten().collect();
        let connect_order = cards::Order::read(34, &flat_offers)?;
        let connected = mover.meet(connect_order)?;
        let own_msgs = match connected {
            cards::Answer::Connected { messages } => messages.into_iter().map(u32::from).collect::<Vec<_>>(),
            other => return Err(Error(format!("unexpected Connect answer: {other:?}"))),
        };
        let all_msgs = ctrl.allgather_words(args.rank, args.world_size, &own_msgs)?;
        let mut can_msg = true;
        for (r, row) in all_msgs.iter().enumerate() {
            for (peer, &flag) in row.iter().enumerate() {
                if r != peer && flag == 0 {
                    can_msg = false;
                }
            }
        }
        let started = mover.meet(cards::Order::Start { messages: can_msg, cpu: args.cpu })?;
        check!(started == cards::Answer::Started, "unexpected Start answer: {started:?}");
        eprintln!("[tp2_bench r{}] RDMA ring started (messages={can_msg})", args.rank);
    }

    Ok((ctrl, step_control, mover))
}

fn run() -> Result<()> {
    let args = Args::parse()?;
    let eval_cases: Vec<EvalCase> = if args.speedbench_30 || args.prefill_suite {
        // The built-in prompts are synthetic. A custom file can supply Quick inputs,
        // but this is still an in-process benchmark without SSE transport.
        let prompts_30: Vec<(String, Vec<u32>)> = if let Some(ref custom) = args.speedbench_prompts {
            custom.clone()
        } else {
            const CATS: [&str; 4] = ["code", "prose", "structured", "qa"];
            (0..30usize)
                .map(|i| {
                    let cat = CATS[i % CATS.len()].to_string();
                    let toks = if i % 4 == 1 {
                        prose_prompt(i, args.prefill_len.max(64))
                    } else {
                        seeded_prompt(args.seed.wrapping_add(0x5B30_u64 + i as u64 * 1997), args.prefill_len.max(64))
                    };
                    (cat, toks)
                })
                .collect()
        };
        let mut cases: Vec<EvalCase> = prompts_30
            .into_iter()
            .enumerate()
            .map(|(i, (cat, toks))| EvalCase {
                role: session::Role::Standard,
                label: if args.prefill_suite { format!("pf_{cat}_{i:02}") } else { format!("sb30_{cat}_{i:02}") },
                category: Some(cat),
                prompts: vec![toks],
                decode_steps: args.decode_steps,
                spec_k: args.spec_k,
                fixed_k: args.fixed_k,
                verify_spec_vs_k0: false,
                verify_golden: false,
            })
            .collect();
        cases.push(EvalCase {
            role: session::Role::Standard,
            label: "golden_exact".to_string(),
            category: None,
            prompts: vec![GOLDEN_FRANCE_PROMPT.to_vec()],
            decode_steps: 64,
            spec_k: args.spec_k.max(4),
            fixed_k: args.fixed_k,
            verify_spec_vs_k0: true,
            verify_golden: args.verify_golden,
        });
        match &args.speedbench_session {
            Some(extra) => session::expand(&cases, extra),
            None => cases,
        }
    } else if args.eval_suite {
        let code_p = args
            .code_prompt_tokens
            .clone()
            .unwrap_or_else(|| code_prompt(0, args.seed, args.prefill_len));
        let prose_p = args
            .prose_prompt_tokens
            .clone()
            .unwrap_or_else(|| prose_prompt(0, args.prefill_len));
        vec![
            EvalCase {
                role: session::Role::Standard,
                label: "code".to_string(),
                category: Some("code".to_string()),
                prompts: vec![code_p],
                decode_steps: args.decode_steps,
                spec_k: args.spec_k,
                fixed_k: args.fixed_k,
                verify_spec_vs_k0: false,
                verify_golden: false,
            },
            EvalCase {
                role: session::Role::Standard,
                label: "prose".to_string(),
                category: Some("prose".to_string()),
                prompts: vec![prose_p],
                decode_steps: args.decode_steps,
                spec_k: args.spec_k,
                fixed_k: args.fixed_k,
                verify_spec_vs_k0: false,
                verify_golden: false,
            },
            EvalCase {
                role: session::Role::Standard,
                label: "golden_exact".to_string(),
                category: None,
                prompts: vec![GOLDEN_FRANCE_PROMPT.to_vec()],
                decode_steps: 64,
                spec_k: args.spec_k.max(4),
                fixed_k: args.fixed_k,
                verify_spec_vs_k0: true,
                verify_golden: args.verify_golden,
            },
        ]
    } else {
        vec![EvalCase {
            role: session::Role::Standard,
            label: args.preset.as_str().to_string(),
            category: None,
            prompts: (0..args.concurrency).map(|s| prompt_for_slot(&args, s)).collect(),
            decode_steps: args.decode_steps,
            spec_k: args.spec_k,
            fixed_k: args.fixed_k,
            verify_spec_vs_k0: args.verify_spec_vs_k0,
            verify_golden: args.verify_golden,
        }]
    };
    let (mut ctrl, mut step_control, mut mover) = load(&args, &eval_cases)?;
    let mut pages_needed = 0u32;
    for ec in &eval_cases {
        let mut sizing_pool = PagePool::new(args.pages);
        let case_total = args.warmup_steps + ec.decode_steps;
        for prompt in &ec.prompts {
            let mut dummy: [Vec<u32>; 4] = Default::default();
            let total_tokens = prompt.len() + case_total + ec.spec_k as usize + 8;
            sizing_pool.ensure_for_tokens(&mut dummy, total_tokens)?;
        }
        pages_needed = pages_needed.max(sizing_pool.pages_used());
    }
    for round in 0..args.warmup_rounds {
        let wp = warmup_prompt_for_round(&args, round);
        let mut warm_pool = PagePool::new(args.pages);
        let mut dummy: [Vec<u32>; 4] = Default::default();
        let total_tokens = wp.len() + args.warmup_decode_steps + args.spec_k as usize + 8;
        warm_pool.ensure_for_tokens(&mut dummy, total_tokens)?;
        pages_needed = pages_needed.max(warm_pool.pages_used());
    }
    if args.c1_tree {
        // Reserve 3 branches * 4 KV sources * 2 pages = 24 disjoint scratch pages for multi-fork `--c1-tree`.
        pages_needed += 24;
    }
    let slabs_needed = pages_needed.div_ceil(args.slab).max(1);
    let slabs: Vec<u32> = (0..slabs_needed).collect();
    let map_ans = mover.obey(Order::Map { slabs })?;
    check!(map_ans == Answer::Done, "failed to map {slabs_needed} KV slab(s): {map_ans:?}");

    ctrl.barrier(100)?;
    if !args.no_warm {
        let t_warm = Instant::now();
        let warm_ans = mover.obey(Order::Warm)?;
        check!(warm_ans == Answer::Done, "unexpected Warm answer: {warm_ans:?}");
        eprintln!("[tp2_bench r{}] warmed in {:.2}s", args.rank, t_warm.elapsed().as_secs_f64());
    }
    if step_control.replay_layers {
        mover.enable_tp2_decode_probe_for(args.c1_tree)?;
        eprintln!("TP2_REPLAY_LAYERS rank={} enabled=true diagnostic_only=true", args.rank);
    }
    ctrl.barrier(200)?;

    // Both warm and measured controllers must see the same lockstep
    // directory, including with --no-warm and asymmetric per-rank budgets.
    let (avg_cap, min_cap) = if args.world_size == 2 {
        let caps = mover.tp2_governor_caps()?;
        eprintln!(
            "TP2_GOVERNOR rank={} avg_cap={} min_layer_cap={} single_pass_rows={}",
            args.rank, caps.0, caps.1, caps.1 / mover_paging::TOP_K as u32,
        );
        caps
    } else {
        (272, 288)
    };

    // Maintain one `Tables` instance for the full persistent `Mover` lifetime so delta page-table
    // tracking stays 100% in sync across warmup `Order::Reset` rounds and the held-out timed run.
    let mut tables = Tables::new(args.pages, args.max_rows as usize);
    let sample = greedy_sample(args.seed);
    // Persistent cross-session read-only `CorpusSam` fed strictly by committed tokens across turns.
    let mut corpus_sam = mover_exec::sam::CorpusSam::new();
    let mut spec_memory = mover_exec::sam::SpecMemory::new();

    // Separate cold starts from measured cases in both ranks' device logs.
    let timing_case = |name: &str, phase: &str| {
        if args.world_size == 2 && std::env::var_os("DS41_TP2_DECODE_TIMING").is_some() {
            eprintln!("TP2_DECODE_CASE rank={} name={name} phase={phase}", args.rank);
        }
    };
    // Optional persistent-server warmed residency session (`--speedbench-warm` / `--warmup-rounds N`):
    // runs sequential prose/code prompts on slot 0 and resets slot 0 between prompts while keeping
    // `OffloadState` GPU-resident experts & captured CUDA graphs warm (0 warmup tokens counted in timed metrics).
    if args.warmup_rounds > 0 {
        let t_warm_session = Instant::now();
        let mut warm_prefill_toks = 0usize;
        let mut warm_decode_toks = 0usize;
        let mut first_round_cold = 0.0f64;
        let mut last_round_cold = 0.0f64;
        for round in 0..args.warmup_rounds {
            timing_case(&format!("warmup_{round}"), "warmup");
            let wp = warmup_prompt_for_round(&args, round);
            warm_prefill_toks += wp.len();
            let chunks = PagedPrefill::plan_chunks(args.world_size, wp.len() as u32, args.max_rows)?;
            let mut w_pool = PagePool::new(args.pages);
            let mut w_tables: [Vec<u32>; 4] = Default::default();
            let mut first_local: Option<u32> = None;
            for span in &chunks {
                let end = (span.start + span.len) as usize;
                w_pool.ensure_for_tokens(&mut w_tables, end)?;
                let chunk_work = Work {
                    copies: Vec::new(),
                    kind: if span.is_last { Kind::PromptEnd as u32 } else { Kind::Prompt as u32 },
                    from: 0,
                    to: LAYERS as u32,
                    parts: vec![Rows {
                        slot: 0,
                        from: span.start,
                        tokens: wp[span.start as usize..end].to_vec(),
                        drafts: Vec::new(),
                        tables: w_tables.clone(),
                        same: [0; 4],
                    }],
                };
                let chunk_words = tables.write(&chunk_work);
                tables.follow(&chunk_words)?;
                let ans = mover.obey(Order::Run {
                    as_many: false,
                    as_shown: false,
                    asked: vec![Asked { prompt: wp.len() as u32, sample }],
                    work: chunk_words,
                })?;
                if span.is_last {
                    first_local = match ans {
                        Answer::Tokens(toks) => toks.first().copied().flatten(),
                        other => return Err(Error(format!("unexpected warmup prefill answer: {other:?}"))),
                    };
                }
            }
            let mut w_tok = if args.rank == 0 {
                ctrl.broadcast_u32(first_local.ok_or_else(|| Error::new("warmup prefill produced no token"))?)?
            } else {
                ctrl.broadcast_u32(0)?
            };
            let mut w_pos = wp.len() as u32;
            let mut w_emitted = 0usize;
            let mut w_ctrl = PldSpecController::new(args.world_size, avg_cap, min_cap)?;
            let mut w_joint = (step_control.joint && joint::eligible(args.spec_mode, args.fixed_k, 1, args.spec_k))
                .then(joint::Session::default);
            w_ctrl.append_tokens(&wp);
            w_ctrl.append_tokens(&[w_tok]);
            if !args.no_corpus_sam {
                corpus_sam.append_turn_committed(&wp);
                corpus_sam.append_committed(&[w_tok]);
                spec_memory.ingest_committed(&wp);
            }
            let mut w_generated: Vec<u32> = vec![w_tok];
            let mut round_cold_sum = 0u64;
            let mut round_batches = 0u64;
            while w_emitted < args.warmup_decode_steps {
                let before = w_emitted;
                let left = args.warmup_decode_steps - w_emitted;
                let max_k = args
                    .spec_k
                    .min((MAX_FAST_DECODE_ROWS as u32).saturating_sub(1))
                    .min(left.saturating_sub(1) as u32);
                let mut drafts: Vec<u32> = Vec::new();
                let mut from_copy = false;
                if max_k > 0 {
                    let pld = match args.spec_mode {
                        SpecMode::Hybrid | SpecMode::Pld => w_ctrl.propose_pld(1, max_k),
                        SpecMode::Dspark => Vec::new(),
                    };
                    if !pld.is_empty() || args.spec_mode == SpecMode::Pld {
                        from_copy = true;
                        drafts = pld;
                    } else {
                        let capped = max_k.min(mover_exec::spec::MAX_SPEC_K);
                        let capped = if w_joint.is_some() {
                            joint::Session::cap(capped.min(args.max_rows.saturating_sub(1)))
                        } else {
                            capped
                        };
                        let d_k = if args.fixed_k {
                            capped
                        } else {
                            w_ctrl.choose_early_stop_k(1, capped, !args.no_early_stop_draft)
                        };
                        if d_k > 0 {
                            let d_ans = mover.obey(Order::Draft {
                                count: d_k,
                                slots: vec![Drafting {
                                    slot: 0,
                                    token: w_tok,
                                    position: w_pos,
                                    depth: d_k,
                                    sample,
                                }],
                            })?;
                            let raw_d = match d_ans {
                                Answer::Drafts(d) => d,
                                other => return Err(Error(format!("unexpected warmup Draft answer: {other:?}"))),
                            };
                            let mut packed = Vec::new();
                            if args.rank == 0 {
                                let p_cold = args.dead_rows_p_cold.unwrap_or_else(|| w_ctrl.p_cold_ewma_q16());
                                let pruned: Vec<u32> = if let Some(session) = w_joint.as_mut() {
                                    // Standalone warmup has no scratch pages or branch packet.
                                    session.cut(&raw_d, p_cold, w_pos, d_k as usize + 1, false).0
                                } else if !args.no_dead_rows {
                                    w_ctrl.prune_dspark_drafts_adaptive(&raw_d, 1, p_cold)
                                } else {
                                    raw_d.tokens.into_iter().take_while(Option::is_some).flatten().collect()
                                };
                                packed.push(pruned.len() as u32);
                                packed.extend_from_slice(&pruned);
                            }
                            let synced = if args.rank == 0 {
                                step_control.broadcast(&mut ctrl, &mover, Phase::Draft, &packed)?
                            } else {
                                step_control.broadcast(&mut ctrl, &mover, Phase::Draft, &[])?
                            };
                            check!(!synced.is_empty(), "empty warmup draft broadcast");
                            let dlen = synced[0] as usize;
                            check!(1 + dlen <= synced.len(), "truncated warmup draft broadcast");
                            drafts = synced[1..1 + dlen].to_vec();
                        }
                    }
                }
                let v_rows = 1 + drafts.len();
                w_pool.ensure_for_tokens(&mut w_tables, w_pos as usize + v_rows)?;
                let w_work = Work {
                    copies: Vec::new(),
                    kind: Kind::Decode as u32,
                    from: 0,
                    to: LAYERS as u32,
                    parts: vec![Rows {
                        slot: 0,
                        from: w_pos,
                        tokens: vec![w_tok],
                        drafts: drafts.clone(),
                        tables: w_tables.clone(),
                        same: [0; 4],
                    }],
                };
                let w_words = tables.write(&w_work);
                tables.follow(&w_words)?;
                let ans = mover.obey(Order::Run {
                    as_many: false,
                    as_shown: false,
                    asked: vec![Asked { prompt: 0, sample }],
                    work: w_words,
                })?;
                let mut frame: Vec<u32> = match ans {
                    Answer::Tokens(toks) => {
                        check!(toks.len() == v_rows, "warmup expected {v_rows} winners, got {}", toks.len());
                        toks.into_iter().map(|t| t.unwrap_or(u32::MAX)).collect()
                    }
                    other => return Err(Error(format!("unexpected warmup decode answer: {other:?}"))),
                };
                let synced = if args.rank == 0 {
                    let ps = mover.last_paging_stats().unwrap_or_default();
                    frame.push(ps.hot_experts);
                    frame.push(ps.cold_experts);
                    step_control.broadcast(&mut ctrl, &mover, Phase::Verify, &frame)?
                } else {
                    step_control.broadcast(&mut ctrl, &mover, Phase::Verify, &[])?
                };
                check!(synced.len() == v_rows + 2, "truncated warmup verify broadcast");
                let w_hot = synced[v_rows];
                let w_cold = synced[v_rows + 1];
                let w_tel = mover_exec::PagingTelemetry::from_counts(w_hot, w_cold);
                round_cold_sum += u64::from(w_cold);
                round_batches += 1;
                let winners: Vec<Option<u32>> =
                    synced[..v_rows].iter().map(|&t| (t != u32::MAX).then_some(t)).collect();
                if drafts.is_empty() {
                    let next = winners[0].ok_or_else(|| Error::new("warmup decode produced no token"))?;
                    w_tok = next;
                    w_ctrl.append_tokens(&[next]);
                    w_ctrl.observe_telemetry(w_tel);
                    if !args.no_corpus_sam {
                        corpus_sam.append_committed(&[next]);
                        w_generated.push(next);
                    }
                    w_pos += 1;
                    w_emitted += 1;
                } else {
                    let neural = if step_control.neural_depth && !args.fixed_k && from_copy {
                        0
                    } else {
                        drafts.len()
                    };
                    let out = w_ctrl.verify_linear_with_neural_prefix(&drafts, &winners, None, left, w_tel, neural)?;
                    check!(
                        !out.emitted.is_empty(),
                        "warmup speculative verify returned 0 tokens (reason={:?})",
                        out.reason
                    );
                    let cut_ans = mover.obey(Order::Cut {
                        slots: vec![Cut { slot: 0, length: w_pos + out.kept_rows, rows: out.kept_rows }],
                    })?;
                    check!(cut_ans == Answer::Done, "unexpected warmup Cut answer: {cut_ans:?}");
                    if !args.no_corpus_sam {
                        corpus_sam.append_committed(&out.emitted);
                        w_generated.extend_from_slice(&out.emitted);
                    }
                    w_tok = *out.emitted.last().unwrap();
                    w_pos += out.kept_rows;
                    w_emitted += out.emitted.len();
                }
                if let Some(session) = w_joint.as_mut() {
                    session.finish(
                        drafts.len(),
                        v_rows,
                        w_emitted - before,
                        w_emitted == args.warmup_decode_steps,
                    );
                }
            }
            if !args.no_corpus_sam && w_generated.len() > 3 {
                spec_memory.ingest_committed(&w_generated);
            }
            warm_decode_toks += w_emitted;
            let avg_cold = round_cold_sum as f64 / round_batches.max(1) as f64;
            if round == 0 {
                first_round_cold = avg_cold;
            }
            last_round_cold = avg_cold;
            let rst = mover.obey(Order::Reset { slots: vec![0] })?;
            check!(rst == Answer::Done, "unexpected warmup Reset answer: {rst:?}");
            ctrl.barrier(2500 + round as u32)?;
        }
        if args.rank == 0 {
            eprintln!(
                "[tp2_bench r0] speedbench-warm complete: rounds={} prefill_toks={} decode_toks={} elapsed={:.2}s \
                 avg_cold_experts={:.1}->{:.1}",
                args.warmup_rounds,
                warm_prefill_toks,
                warm_decode_toks,
                t_warm_session.elapsed().as_secs_f64(),
                first_round_cold,
                last_round_cold
            );
        }
        ctrl.barrier(290)?;
    }

    step_control.report("warmup");
    let mut suite_code_tok_s: Option<f64> = None;
    let mut suite_prose_tok_s: Option<f64> = None;
    let mut sb30_by_cat: std::collections::BTreeMap<String, Vec<f64>> = std::collections::BTreeMap::new();
    let mut sb30_all: Vec<f64> = Vec::new();
    let mut sb30_emitted = 0usize;
    let mut sb30_eos = 0usize;
    let mut session_check = session::Check::default();
    // Size slabs for the full suite above. Keep the original corpus, slot resets and
    // residency history up to the selected prompt, then stop before scoring the suite.
    let eval_case_count = args.speedbench_replay.map_or(eval_cases.len(), |index| index + 1);
    for (case_idx, eval_case) in eval_cases.into_iter().take(eval_case_count).enumerate() {
        let targeted = args.speedbench_replay == Some(case_idx);
        let mut spec_scores = replay::Scores::default();
        let mut spec_first_local = None;
        let mut replay_steps = Vec::new();
        let auxiliary = eval_case.role.auxiliary();
        timing_case(&eval_case.label, if auxiliary || args.warmup_steps > 0 { "warmup" } else { "measure" });
        let case_concurrency = eval_case.prompts.len();
        let total_decode = args.warmup_steps + eval_case.decode_steps;
        let length = length::Policy::for_case(args.speedbench_eos, auxiliary || eval_case.category.is_some());
        let length_policy = length.label();
        let case_spec_k = eval_case.spec_k;
        let case_fixed_k = eval_case.fixed_k;
        let neural_depth = step_control.neural_depth && case_concurrency == 1 && !case_fixed_k;
        let c1_joint =
            step_control.joint && joint::eligible(args.spec_mode, case_fixed_k, case_concurrency, case_spec_k);
        let mut joint_session = c1_joint.then(joint::Session::default);

        // Reset page pool so held-out timed prefill allocates clean disjoint physical pages across all `C` slots.
        let mut page_pool = PagePool::new(args.pages);
        // Reserve 3 * 4 * 2 = 24 strictly disjoint scratch KV pages (`dag_scratch_page_id`) for multi-fork `--c1-tree`.
        let multi_fork_scratch_base: Option<u32> = if args.c1_tree && case_concurrency == 1 {
            let base = page_pool.alloc_page()?;
            for offset in 1..24u32 {
                let p = page_pool.alloc_page()?;
                check!(p == base + offset, "non-contiguous scratch page allocation");
            }
            Some(base)
        } else {
            None
        };

        struct PrefillChunkStat {
            len: u32,
            wall_ms: f64,
            gpu_ms: f64,
            nvme_ms: f64,
            put_ms: f64,
            cold: u32,
            pf_hits: u32,
            pruned: usize,
            staged_hits: u32,
            direct_w2_layers: u32,
        }
        let mut prefill_chunk_stats: Vec<PrefillChunkStat> = Vec::new();
        let mut total_prefill_tokens = 0usize;
        let mut slots: Vec<SlotState> = Vec::with_capacity(case_concurrency);
        let hint_engram = args.world_size == 2
            && !args.no_engram
            && matches!(std::env::var("DS41_ENGRAM_LOOKAHEAD").as_deref(), Ok("1" | "idle"));
        let t_prefill = Instant::now();
        for (slot_idx, prompt) in eval_case.prompts.into_iter().enumerate() {
            let slot_id = slot_idx as u32;
            let chunks = PagedPrefill::plan_chunks(args.world_size, prompt.len() as u32, args.max_rows)?;
            let mut slot_tables: [Vec<u32>; 4] = Default::default();
            let mut first_tok_local: Option<u32> = None;
            let lm_eligible = args.world_size == 2 && args.max_rows >= 12_288 && PagedPrefill::layer_major_enabled();
            let mut ci = 0usize;
            while ci < chunks.len() {
                let span = chunks[ci];
                let can_pair = lm_eligible
                && ci + 1 < chunks.len()
                && !span.is_last
                && span.len == chunks[ci + 1].len
                && span.len >= 8_192
                // Each TP2 half needs an even stride without rounding into the other half.
                && (span.len & 3) == 0
                && (prompt.len() as u32).saturating_sub(span.start + span.len) >= mover_exec::prefill::CED_L20_TAIL
                && paired::admit(&mut ctrl, args.rank, slot_id, span.start, prompt.len() as u32, args.max_rows)?;
            if can_pair {
                let span1 = chunks[ci + 1];
                let end0 = (span.start + span.len) as usize;
                page_pool.ensure_for_tokens(&mut slot_tables, end0)?;
                let work0 = Work {
                    copies: Vec::new(),
                    kind: Kind::Prompt as u32,
                    from: 0,
                    to: LAYERS as u32,
                    parts: vec![Rows {
                        slot: slot_id,
                        from: span.start,
                        tokens: prompt[span.start as usize..end0].to_vec(),
                        drafts: Vec::new(),
                        tables: slot_tables.clone(),
                        same: [0; 4],
                    }],
                };
                let w0 = tables.write(&work0);
                tables.follow(&w0)?;

                let end1 = (span1.start + span1.len) as usize;
                page_pool.ensure_for_tokens(&mut slot_tables, end1)?;
                let work1 = Work {
                    copies: Vec::new(),
                    kind: if span1.is_last { Kind::PromptEnd as u32 } else { Kind::Prompt as u32 },
                    from: 0,
                    to: LAYERS as u32,
                    parts: vec![Rows {
                        slot: slot_id,
                        from: span1.start,
                        tokens: prompt[span1.start as usize..end1].to_vec(),
                        drafts: Vec::new(),
                        tables: slot_tables.clone(),
                        same: [0; 4],
                    }],
                };
                let w1 = tables.write(&work1);
                tables.follow(&w1)?;

                let asked_pair = [Asked { prompt: prompt.len() as u32, sample }];
                let t_chunk = Instant::now();
                let ans = mover.run_prefill_pair(false, &asked_pair, &w0, &asked_pair, &w1)?;
                let chunk_wall_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
                let cps = mover.last_paging_stats().unwrap_or_default();
                let chunk_nvme_ms = cps.nvme_us as f64 / 1000.0;
                let chunk_put_ms = cps.gpu_put_us as f64 / 1000.0;
                let chunk_gpu_ms = (chunk_wall_ms - chunk_nvme_ms - chunk_put_ms).max(0.0);
                prefill_chunk_stats.push(PrefillChunkStat {
                    len: span.len + span1.len,
                    wall_ms: chunk_wall_ms,
                    gpu_ms: chunk_gpu_ms,
                    nvme_ms: chunk_nvme_ms,
                    put_ms: chunk_put_ms,
                    cold: cps.cold_experts,
                    pf_hits: cps.prefetch_hits,
                    pruned: cps.prefill_pruned,
                    staged_hits: cps.staged_hits,
                    direct_w2_layers: cps.direct_w2_layers,
                });
                if span1.is_last {
                    first_tok_local = match ans {
                        Answer::Tokens(toks) => toks.first().copied().flatten(),
                        other => return Err(Error(format!("unexpected prefill pair answer: {other:?}"))),
                    };
                }
                ci += 2;
                continue;
            }
            let end = (span.start + span.len) as usize;
            page_pool.ensure_for_tokens(&mut slot_tables, end)?;
            let chunk_work = Work {
                copies: Vec::new(),
                kind: if span.is_last { Kind::PromptEnd as u32 } else { Kind::Prompt as u32 },
                from: 0,
                to: LAYERS as u32,
                parts: vec![Rows {
                    slot: slot_id,
                    from: span.start,
                    tokens: prompt[span.start as usize..end].to_vec(),
                    drafts: Vec::new(),
                    tables: slot_tables.clone(),
                    same: [0; 4],
                }],
            };
            let chunk_words = tables.write(&chunk_work);
            tables.follow(&chunk_words)?;
            let t_chunk = Instant::now();
            // Production drive sends Ahead before a prompt pass. Keep that work
            // inside the measured interval, and only use known prompt tokens.
            if hint_engram
                && let Some(&next) = chunks.get(ci + 1)
                && let Some(window) = mover_exec::prefill::next_engram_window(span, next, prompt.len())
            {
                mover.obey(Order::Ahead {
                    slot: slot_id,
                    from: window.start as u32,
                    tokens: prompt[window].to_vec(),
                })?;
            }
            let ans = mover.obey(Order::Run {
                as_many: false,
                as_shown: false,
                asked: vec![Asked { prompt: prompt.len() as u32, sample }],
                work: chunk_words,
            })?;
            let chunk_wall_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
            let cps = mover.last_paging_stats().unwrap_or_default();
            let chunk_nvme_ms = cps.nvme_us as f64 / 1000.0;
            let chunk_put_ms = cps.gpu_put_us as f64 / 1000.0;
            let chunk_gpu_ms = (chunk_wall_ms - chunk_nvme_ms - chunk_put_ms).max(0.0);
            prefill_chunk_stats.push(PrefillChunkStat {
                len: span.len,
                wall_ms: chunk_wall_ms,
                gpu_ms: chunk_gpu_ms,
                nvme_ms: chunk_nvme_ms,
                put_ms: chunk_put_ms,
                cold: cps.cold_experts,
                pf_hits: cps.prefetch_hits,
                pruned: cps.prefill_pruned,
                staged_hits: cps.staged_hits,
                direct_w2_layers: cps.direct_w2_layers,
            });
            if span.is_last {
                first_tok_local = match ans {
                    Answer::Tokens(toks) => toks.first().copied().flatten(),
                    other => return Err(Error(format!("unexpected prefill Run answer: {other:?}"))),
                };
            }
            ci += 1;
        }
        if targeted {
            spec_first_local = first_tok_local;
        }
        let first_tok = if args.rank == 0 {
            let tok = first_tok_local.ok_or_else(|| Error::new("rank 0 produced no token on prefill"))?;
            ctrl.broadcast_u32(tok)?
        } else {
            ctrl.broadcast_u32(0)?
        };
        let mut pld_ctrl = PldSpecController::new(args.world_size, avg_cap, min_cap)?;
        pld_ctrl.append_tokens(&prompt);
        pld_ctrl.append_tokens(&[first_tok]);
        total_prefill_tokens += prompt.len();
        let pos = prompt.len() as u32;
        slots.push(SlotState {
            slot: slot_id,
            prompt,
            tables: slot_tables,
            cur_tok: first_tok,
            pos,
            generated: vec![first_tok],
            emitted: 0,
            pld_ctrl,
        });
    }
    let prefill_secs = t_prefill.elapsed().as_secs_f64();

        ctrl.barrier(300 + (case_idx as u32) * 100)?;
        let mut step_ms: Vec<f64> = Vec::with_capacity(eval_case.decode_steps);
        let mut draft_ms: Vec<f64> = Vec::with_capacity(eval_case.decode_steps);
        let mut draft_gpu_ms: Vec<f64> = Vec::with_capacity(eval_case.decode_steps);
        let mut verify_ms: Vec<f64> = Vec::with_capacity(eval_case.decode_steps);
        let mut cut_ms: Vec<f64> = Vec::with_capacity(eval_case.decode_steps);
    let mut t_decode = Instant::now();
    let mut timed_started = args.warmup_steps == 0;
    let mut timed_emitted = 0usize;
    let mut timed_accepted = 0usize;
    let mut timed_slot_steps = 0usize;
    let mut timed_batches = 0usize;
    let mut dead_pruned_drafts = 0usize;
    let mut sam_chained_drafts = 0usize;
    let mut corpus_skips = 0usize;
    let mut corpus_chained_drafts = 0usize;
    let mut proposals = [Proposals::default(); 5];
    let audit_c1 = args.rank == 0 && case_concurrency == 1 && !args.c1_tree
        && std::env::var("DS41_TP2_C1_AUDIT").as_deref() == Ok("1");
    let mut audit_steps = Vec::new();
    let mut step_trace = (case_concurrency == 1 && std::env::var("DS41_TP2_STEP_TRACE").as_deref() == Ok("1"))
        .then(|| Vec::with_capacity(total_decode));
    let mut chains = step::ChainStats::default();
    let mut c1_tree_forks = 0usize;
    let mut c1_tree_multi_steps = 0usize;
    let mut c1_tree_alt_hits = 0usize;
    let mut last_step_tel = mover_exec::PagingTelemetry::from_counts(40, 0);
    let mut sum_proposed_k = 0usize;
    let mut sum_pruned_k = 0usize;
    let mut sum_hot_experts = 0u64;
    let mut sum_cold_experts = 0u64;
    let mut sum_nvme_us = 0u64;
    let mut sum_resumed_bytes = 0u64;
    let mut sum_prefetch_hits = 0u64;
    let mut sum_gpu_put_us = 0u64;

    loop {
        if !timed_started && slots.iter().all(|s| !length.active(s.cur_tok, s.emitted, args.warmup_steps)) {
            ctrl.barrier(350 + (case_idx as u32) * 100)?;
            timing_case(&eval_case.label, "measure");
            t_decode = Instant::now();
            timed_started = true;
        }
        let active_indices: Vec<usize> = slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let target = if !timed_started { args.warmup_steps } else { total_decode };
                length.active(s.cur_tok, s.emitted, target).then_some(i)
            })
            .collect();
        if active_indices.is_empty() {
            if timed_started {
                break;
            }
            continue;
        }

        let t_step = Instant::now();
        let active_c = active_indices.len() as u32;
        let target_limit = if !timed_started { args.warmup_steps } else { total_decode };
        // Keep the full batched verify pass strictly within `MAX_FAST_DECODE_ROWS = 48` (captured CUDA graphs).
        let graph_row_k_cap = (MAX_FAST_DECODE_ROWS as u32 / active_c).saturating_sub(1);

        // Phase 1: Propose speculative drafts per active slot (PLD first, then batched DSpark + dead-row pruning).
        let t_draft = Instant::now();
        let mut slot_drafts: Vec<Vec<u32>> = vec![Vec::new(); active_indices.len()];
        let mut active_tree: Option<mover_exec::tree::MultiForkTree> = None;
        let mut dspark_reqs: Vec<(usize, Drafting)> = Vec::new();
        let mut source = Proposal::Direct;
        let mut raw_neural = None;
        let mut kept_neural = 0;
        let mut same_first = false;
        let mut batch_proposed_k = 0usize;
        for (pos_in_batch, &slot_idx) in active_indices.iter().enumerate() {
            let phase_left = target_limit - slots[slot_idx].emitted;
            let max_k = case_spec_k.min(graph_row_k_cap).min(phase_left.saturating_sub(1) as u32);
            if max_k == 0 {
                continue;
            }
            let pld_drafts = match args.spec_mode {
                SpecMode::Hybrid | SpecMode::Pld => slots[slot_idx].pld_ctrl.propose_pld(active_c, max_k),
                SpecMode::Dspark => Vec::new(),
            };
            if !pld_drafts.is_empty() || args.spec_mode == SpecMode::Pld {
                if !pld_drafts.is_empty() { source = Proposal::Local; }
                batch_proposed_k += pld_drafts.len();
                slot_drafts[pos_in_batch] = pld_drafts;
            } else {
                // Zero-GPU-cost cross-session `CorpusSam` + O(1) `SpecMemory` skip (`0.00 ms` draft!).
                let corpus_skip = if !args.no_corpus_sam && args.spec_mode == SpecMode::Hybrid {
                    let cs = slots[slot_idx].pld_ctrl.propose_corpus_skip(&corpus_sam, active_c, max_k);
                    if !cs.is_empty() {
                        cs
                    } else {
                        slots[slot_idx].pld_ctrl.propose_spec_memory_skip(&spec_memory, active_c, max_k)
                    }
                } else {
                    Vec::new()
                };
                if !corpus_skip.is_empty() {
                    if timed_started {
                        corpus_skips += 1;
                    }
                    source = Proposal::Corpus;
                    batch_proposed_k += corpus_skip.len();
                    slot_drafts[pos_in_batch] = corpus_skip;
                    continue;
                }
                // Default (`!fixed_k`): live `DYNAMIC_K` + `C=1` `5 -> 7 -> 8` (`Slots::UNSURE = 9`)
                // streak promotion capped by confidence-gated `early_stop_draft_depth` so low-survival
                // prose steps skip GPU Markov rollout steps that `dead_rows` would immediately prune.
                // `--fixed-k`: bypasses governor/early-stop for clean fixed `K=3`/`4`/`5` A/B sweeps.
                let depth_cap = if active_c == 1 {
                    mover_exec::spec::MAX_SPEC_K
                } else {
                    mover_exec::spec::LONG_DRAFT_DEPTH
                };
                let capped = max_k.min(depth_cap);
                let capped = if c1_joint {
                    joint::Session::cap(capped.min(args.max_rows.saturating_sub(1)))
                } else {
                    capped
                };
                let d_k = if case_fixed_k {
                    capped
                } else {
                    slots[slot_idx]
                        .pld_ctrl
                        .choose_early_stop_k(active_c, capped, !args.no_early_stop_draft)
                };
                if d_k > 0 {
                    let s = &slots[slot_idx];
                    dspark_reqs.push((
                        pos_in_batch,
                        Drafting { slot: s.slot, token: s.cur_tok, position: s.pos, depth: d_k, sample },
                    ));
                }
            }
        }

        let mut step_draft_gpu_ms = 0.0f64;
        if !dspark_reqs.is_empty() {
            source = Proposal::Neural;
            let max_depth = dspark_reqs.iter().map(|(_, d)| d.depth).max().unwrap_or(0);
            let drafting_vec: Vec<Drafting> = dspark_reqs.iter().map(|(_, d)| *d).collect();
            let t_draft_gpu = Instant::now();
            let draft_ans = mover.obey(Order::Draft { count: max_depth, slots: drafting_vec })?;
            step_draft_gpu_ms = t_draft_gpu.elapsed().as_secs_f64() * 1000.0;
            let all_drafts = match draft_ans {
                Answer::Drafts(d) => d,
                other => return Err(Error(format!("unexpected Draft answer: {other:?}"))),
            };
            // The optional C1 prefix count follows the primary tokens in the same
            // frame. Both ranks need it before choosing the next neural depth.
            let mut packed = Vec::new();
            if args.rank == 0 {
                for (req_i, &(pos_in_batch, req)) in dspark_reqs.iter().enumerate() {
                    let slot_idx = active_indices[pos_in_batch];
                    let start = req_i * max_depth as usize;
                    let want = req.depth as usize;
                    let end = (start + want).min(all_drafts.tokens.len());
                    let sure_end = (start + want).min(all_drafts.sure.len());
                    let seen_end = (start + want).min(all_drafts.seen.len());
                    let slice = Drafts {
                        tokens: all_drafts.tokens[start..end].to_vec(),
                        sure: if start < sure_end { all_drafts.sure[start..sure_end].to_vec() } else { Vec::new() },
                        seen: if start < seen_end { all_drafts.seen[start..seen_end].to_vec() } else { Vec::new() },
                        other: if dspark_reqs.len() == 1 { all_drafts.other.clone() } else { Vec::new() },
                        after: if dspark_reqs.len() == 1 { all_drafts.after.clone() } else { Vec::new() },
                    };
                    let raw_len = slice.tokens.iter().take_while(|t| t.is_some()).count();
                    batch_proposed_k += raw_len;
                    let p_cold_q16 = args
                        .dead_rows_p_cold
                        .unwrap_or_else(|| slots[slot_idx].pld_ctrl.p_cold_ewma_q16());
                    let mut trace = (audit_c1 && timed_started).then_some(DraftCut::Disabled);
                    let mut fork_branches: Vec<mover_exec::tree::TreeBranch> = Vec::new();
                    let mut chain_limit = graph_row_k_cap;
                    let mut pruned: Vec<u32> = if let Some(session) = joint_session.as_mut() {
                        let s = &slots[slot_idx];
                        let rows = (target_limit - s.emitted).min(MAX_FAST_DECODE_ROWS).min(args.max_rows as usize);
                        let rows = s.pld_ctrl.c1_verify_limit(rows);
                        chain_limit = chain_limit.min(rows.saturating_sub(1) as u32);
                        let (primary, branch) = session.cut(
                            &slice, p_cold_q16, s.pos, rows, multi_fork_scratch_base.is_some(),
                        );
                        fork_branches.extend(branch);
                        primary
                    } else if args.no_dead_rows {
                        slice.tokens.iter().take_while(|t| t.is_some()).flatten().copied().collect()
                    } else if let Some(cut) = trace.as_mut() {
                        slots[slot_idx].pld_ctrl.prune_dspark_drafts_observed(
                            &slice,
                            active_c,
                            p_cold_q16,
                            |decision| *cut = decision,
                        )
                    } else {
                        slots[slot_idx].pld_ctrl.prune_dspark_drafts_adaptive(&slice, active_c, p_cold_q16)
                    };
                    if timed_started {
                        dead_pruned_drafts += raw_len.saturating_sub(pruned.len());
                    }
                    kept_neural = pruned.len();
                    if !args.no_sam_chain && fork_branches.is_empty()
                        && step::may_chain(step_control.priced_tail, case_fixed_k, active_c, raw_len, kept_neural)
                    {
                        let phase_left = target_limit - slots[slot_idx].emitted;
                        let chain_cap = chain_limit
                            .min(case_spec_k)
                            .min(phase_left.saturating_sub(1) as u32)
                            .min(mover_exec::spec::MAX_SPEC_K);
                        let chained = slots[slot_idx]
                            .pld_ctrl
                            .chain_sam_after_dspark(active_c, &pruned, chain_cap);
                        if !chained.is_empty() {
                            if timed_started {
                                sam_chained_drafts += chained.len();
                            }
                            pruned.extend_from_slice(&chained);
                        } else if !args.no_corpus_sam {
                            let mut c_chain = slots[slot_idx].pld_ctrl.chain_corpus_after_dspark(
                                &corpus_sam,
                                active_c,
                                &pruned,
                                chain_cap,
                            );
                            if c_chain.is_empty() {
                                c_chain = slots[slot_idx].pld_ctrl.chain_spec_memory_after_dspark(
                                    &spec_memory,
                                    active_c,
                                    &pruned,
                                    chain_cap,
                                );
                            }
                            if timed_started {
                                corpus_chained_drafts += c_chain.len();
                            }
                            pruned.extend_from_slice(&c_chain);
                        }
                    }
                    same_first = kept_neural < raw_len
                        && pruned.len() > kept_neural
                        && slice.tokens[kept_neural] == Some(pruned[kept_neural]);
                    // Optional single-stream multi-fork `c1_tree` (`1..=3` branches on hot `p_cold <= 0.05`
                    // steps, `<= 1` branch on warmer steps) using DSpark's 2nd/3rd-best candidates + SAM.
                    if !c1_joint && multi_fork_scratch_base.is_some() && active_c == 1 && !pruned.is_empty() {
                        let phase_left = target_limit - slots[slot_idx].emitted;
                        let tree_max_rows = MAX_FAST_DECODE_ROWS.min(1 + phase_left.saturating_sub(1)).min(MAX_C1_TREE_ROWS);
                        let corpus_ref = (!args.no_corpus_sam).then_some(&corpus_sam);
                        if let Some(tree) = slots[slot_idx].pld_ctrl.propose_c1_multi_fork(
                            &slice,
                            &pruned,
                            corpus_ref,
                            last_step_tel,
                            tree_max_rows,
                        )? {
                            fork_branches = tree.branches;
                        }
                    }
                    packed.push(pruned.len() as u32);
                    packed.extend_from_slice(&pruned);
                    if let Some(cut) = trace {
                        raw_neural = Some((slice, cut));
                    }
                    if neural_depth {
                        packed.push(kept_neural as u32);
                    }
                    if multi_fork_scratch_base.is_some() && active_c == 1 {
                        packed.push(fork_branches.len() as u32);
                        for b in &fork_branches {
                            packed.push(b.fork_at as u32);
                            packed.push(b.tokens.len() as u32);
                            packed.extend_from_slice(&b.tokens);
                        }
                    }
                }
            }
            let synced = if args.rank == 0 {
                step_control.broadcast(&mut ctrl, &mover, Phase::Draft, &packed)?
            } else {
                step_control.broadcast(&mut ctrl, &mover, Phase::Draft, &[])?
            };
            let mut cursor = 0usize;
            for &(pos_in_batch, _) in &dspark_reqs {
                check!(cursor < synced.len(), "truncated broadcast draft list");
                let len = synced[cursor] as usize;
                cursor += 1;
                check!(cursor + len <= synced.len(), "truncated broadcast draft payload");
                let primary = synced[cursor..cursor + len].to_vec();
                cursor += len;
                if neural_depth {
                    check!(cursor < synced.len(), "missing neural prefix count");
                    kept_neural = synced[cursor] as usize;
                    check!(kept_neural <= len, "neural prefix exceeds primary draft length");
                    cursor += 1;
                }
                if multi_fork_scratch_base.is_some() && active_c == 1 {
                    check!(cursor < synced.len(), "truncated broadcast multi_fork count");
                    let n_branches = synced[cursor] as usize;
                    cursor += 1;
                    let mut branches = Vec::with_capacity(n_branches);
                    for _ in 0..n_branches {
                        check!(cursor + 2 <= synced.len(), "truncated broadcast multi_fork header");
                        let fork_at = synced[cursor] as usize;
                        let blen = synced[cursor + 1] as usize;
                        cursor += 2;
                        check!(cursor + blen <= synced.len(), "truncated broadcast multi_fork payload");
                        let toks = synced[cursor..cursor + blen].to_vec();
                        cursor += blen;
                        branches.push(mover_exec::tree::TreeBranch { fork_at, tokens: toks });
                    }
                    if !branches.is_empty() {
                        active_tree = Some(
                            mover_exec::tree::MultiForkTree::new(primary.clone(), branches, MAX_FAST_DECODE_ROWS)
                                .map_err(|e| Error(e.0))?,
                        );
                    }
                }
                slot_drafts[pos_in_batch] = primary;
            }
            check!(cursor == synced.len(), "trailing draft broadcast words");
        }
        let step_draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
        let batch_pruned_k: usize = slot_drafts.iter().map(Vec::len).sum();

        // Phase 2: One batched `PagedDecode` verify pass across all `active_c` slots (<= 48 rows, captured graphs).
        let t_verify = Instant::now();
        let mut copies: Vec<Copied> = Vec::new();
        let extra_parts = active_tree.as_ref().map_or(0, |t| t.branches.len());
        let mut parts: Vec<Rows> = Vec::with_capacity(active_indices.len() + extra_parts);
        let mut asked: Vec<Asked> = Vec::with_capacity(active_indices.len() + extra_parts);
        let mut total_verify_rows = 0usize;
        for (pos_in_batch, &slot_idx) in active_indices.iter().enumerate() {
            let drafts = &slot_drafts[pos_in_batch];
            let v_rows = 1 + drafts.len();
            total_verify_rows += v_rows;
            let s = &mut slots[slot_idx];
            let max_branch_end = active_tree
                .as_ref()
                .map_or(0, |t| t.branches.iter().map(|b| b.fork_at + 1 + b.tokens.len()).max().unwrap_or(0));
            let need_toks = s.pos as usize + v_rows.max(max_branch_end);
            page_pool.ensure_for_tokens(&mut s.tables, need_toks)?;
            parts.push(Rows {
                slot: s.slot,
                from: s.pos,
                tokens: vec![s.cur_tok],
                drafts: drafts.clone(),
                tables: s.tables.clone(),
                same: [0; 4],
            });
            asked.push(Asked { prompt: 0, sample });
        }
        if let (Some(tree), Some(scratch_base)) = (&active_tree, multi_fork_scratch_base) {
            let s = &slots[0];
            let mut order_branches: Vec<Branch> = Vec::with_capacity(tree.branches.len());
            let mut branch_parts: Vec<Rows> = Vec::with_capacity(tree.branches.len());
            for (b_idx, branch) in tree.branches.iter().enumerate() {
                let alt_slot = (1 + b_idx) as u32;
                let alt_from = s.pos + branch.fork_at as u32 + 1;
                let alt_len = branch.tokens.len();
                let mut alt_tables = s.tables.clone();
                for (src_idx, &layer) in SOURCES.iter().enumerate() {
                    let tok_per_entry = if halves(layer) { 2 } else { 1 };
                    let first_entry = (alt_from as usize) / tok_per_entry;
                    let last_entry = ((alt_from as usize) + alt_len - 1) / tok_per_entry;
                    let p_start = first_entry / PAGE;
                    let p_end = last_entry / PAGE;
                    for p in p_start..=p_end {
                        let k = p - p_start;
                        check!(k < 2, "branch {b_idx} spanned > 2 pages");
                        let orig = s.tables[src_idx][p];
                        let dst = mover_exec::tree::dag_scratch_page_id(
                            scratch_base,
                            b_idx as u32,
                            src_idx as u32,
                            k as u32,
                        );
                        alt_tables[src_idx][p] = dst;
                        if p == p_start {
                            copies.push(Copied { from: orig, to: dst });
                        }
                    }
                }
                order_branches.push(Branch {
                    slot: alt_slot,
                    depth: branch.fork_at as u32,
                    length: alt_len as u32,
                });
                branch_parts.push(Rows {
                    slot: alt_slot,
                    from: alt_from,
                    tokens: vec![branch.tokens[0]],
                    drafts: branch.tokens[1..].to_vec(),
                    tables: alt_tables,
                    same: [0; 4],
                });
                total_verify_rows += alt_len;
            }
            let br_ans = mover.obey(Order::Branch { slot: 0, base: s.pos, branches: order_branches })?;
            check!(br_ans == Answer::Done, "unexpected Branch answer: {br_ans:?}");
            for bp in branch_parts {
                parts.push(bp);
                asked.push(Asked { prompt: 0, sample });
            }
            if timed_started {
                c1_tree_forks += tree.branches.len();
                if tree.branches.len() > 1 {
                    c1_tree_multi_steps += 1;
                }
            }
        }
        check!(
            total_verify_rows <= MAX_FAST_DECODE_ROWS,
            "batched verify rows {total_verify_rows} exceeded MAX_FAST_DECODE_ROWS ({MAX_FAST_DECODE_ROWS})"
        );
        let decode_work = Work {
            copies,
            kind: Kind::Decode as u32,
            from: 0,
            to: LAYERS as u32,
            parts,
        };
        let words = tables.write(&decode_work);
        tables.follow(&words)?;
        let ans = spec_scores.run(&mut mover, targeted, asked, words)?;
        let mut local_frame: Vec<u32> = match ans {
            Answer::Tokens(toks) => {
                check!(toks.len() == total_verify_rows, "expected {total_verify_rows} winners, got {}", toks.len());
                toks.into_iter().map(|t| t.unwrap_or(u32::MAX)).collect()
            }
            other => return Err(Error(format!("unexpected decode Run answer: {other:?}"))),
        };
        // Piggyback rank-0 per-step `[hot_experts, cold_experts, nvme_us, gpu_put_us]` onto the winner
        // broadcast frame so all ranks feed identical live `DYNAMIC_K` telemetry with zero extra RTT.
        // Passive tracing also takes the follower's lock-free snapshot. It must
        // never replace the leader's feedback or alter the broadcast length.
        let local_stats = (args.rank == 0 || step_trace.is_some())
            .then(|| mover.last_paging_stats().unwrap_or_default());
        let synced_frame = if args.rank == 0 {
            let pstats = local_stats.unwrap();
            if timed_started {
                sum_resumed_bytes += pstats.resumed_bytes;
                sum_prefetch_hits += u64::from(pstats.prefetch_hits);
            }
            local_frame.push(pstats.hot_experts);
            local_frame.push(pstats.cold_experts);
            local_frame.push(pstats.nvme_us.min(u64::from(u32::MAX)) as u32);
            local_frame.push(pstats.gpu_put_us.min(u64::from(u32::MAX)) as u32);
            step_control.broadcast(&mut ctrl, &mover, Phase::Verify, &local_frame)?
        } else {
            step_control.broadcast(&mut ctrl, &mover, Phase::Verify, &[])?
        };
        check!(
            synced_frame.len() == total_verify_rows + 4,
            "expected {} words in verify broadcast frame, got {}",
            total_verify_rows + 4,
            synced_frame.len()
        );
        let step_hot_experts = synced_frame[total_verify_rows];
        let step_cold_experts = synced_frame[total_verify_rows + 1];
        let step_nvme_us = u64::from(synced_frame[total_verify_rows + 2]);
        let step_gpu_put_us = u64::from(synced_frame[total_verify_rows + 3]);
        let step_tel = mover_exec::PagingTelemetry::from_counts(step_hot_experts, step_cold_experts);
        last_step_tel = step_tel;
        let winners: Vec<Option<u32>> = synced_frame[..total_verify_rows]
            .iter()
            .map(|&t| (t != u32::MAX).then_some(t))
            .collect();
        let step_verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
        let prior_cold = step_trace.as_ref().map(|_| slots[0].pld_ctrl.p_cold_ewma_q16());

        // Phase 3: Lossless per-slot verification & `Order::Join` / `Order::Cut`.
        let t_cut = Instant::now();
        let mut cuts: Vec<Cut> = Vec::new();
        let mut win_off = 0usize;
        let mut batch_accepted = 0usize;
        let mut batch_emitted = 0usize;
        let mut tree_rows = None;
        if let Some(tree) = active_tree {
            let phase_left = target_limit - slots[0].emitted;
            let s = &mut slots[0];
            let outcome = s.pld_ctrl.verify_multi_fork_with_neural_prefix(
                &tree, &winners, length.eos(), phase_left, step_tel, neural_depth.then_some(kept_neural),
            );
            check!(
                !outcome.tokens.is_empty(),
                "c1_tree verify returned 0 tokens (reason={:?})",
                outcome.reason
            );
            if targeted {
                tree_rows = Some(spec_scores.align_tree(s.emitted, &tree, &outcome)?);
            }
            source = Proposal::Tree;
            batch_accepted = outcome.accepted_drafts;
            let n = outcome.tokens.len();
            if let Some(b_idx) = outcome.winning_branch {
                let win_slot = (1 + b_idx) as u32;
                let kept_b = outcome.kept_branch_rows as u32;
                let join_ans = mover.obey(Order::Join { slot: 0, winner: Some(win_slot), kept: kept_b })?;
                check!(join_ans == Answer::Done, "unexpected Join(Some({win_slot})) answer: {join_ans:?}");
                if timed_started {
                    c1_tree_alt_hits += 1;
                }
            } else {
                let join_ans = mover.obey(Order::Join { slot: 0, winner: None, kept: 0 })?;
                check!(join_ans == Answer::Done, "unexpected Join(None) answer: {join_ans:?}");
                cuts.push(Cut { slot: 0, length: s.pos + n as u32, rows: n as u32 });
            }
            s.generated.extend_from_slice(&outcome.tokens);
            s.cur_tok = *outcome.tokens.last().unwrap();
            s.pos += n as u32;
            s.emitted += n;
            batch_emitted += n;
        } else {
            for (pos_in_batch, &slot_idx) in active_indices.iter().enumerate() {
                let drafts = &slot_drafts[pos_in_batch];
                let v_rows = 1 + drafts.len();
                let slot_winners = &winners[win_off..win_off + v_rows];
                win_off += v_rows;
                let phase_left = target_limit - slots[slot_idx].emitted;
                let s = &mut slots[slot_idx];
                let from = s.pos;
                if drafts.is_empty() {
                    let next_tok = slot_winners[0].ok_or_else(|| Error::new("decode step produced no token"))?;
                    s.cur_tok = next_tok;
                    s.generated.push(next_tok);
                    s.pld_ctrl.append_tokens(&[next_tok]);
                    s.pld_ctrl.observe_telemetry(step_tel);
                    s.pos += 1;
                    s.emitted += 1;
                    batch_emitted += 1;
                } else {
                    let neural = if neural_depth { kept_neural } else { drafts.len() };
                    let outcome = s.pld_ctrl.verify_linear_with_neural_prefix(
                        drafts, slot_winners, length.eos(), phase_left, step_tel, neural,
                    )?;
                    check!(
                        !outcome.emitted.is_empty(),
                        "speculative verify returned 0 tokens on slot {} (reason={:?})",
                        s.slot,
                        outcome.reason
                    );
                    batch_accepted += outcome.accepted_drafts as usize;
                    let n = outcome.emitted.len();
                    s.generated.extend_from_slice(&outcome.emitted);
                    s.cur_tok = *outcome.emitted.last().unwrap();
                    s.pos += outcome.kept_rows;
                    s.emitted += n;
                    batch_emitted += n;
                }
                cuts.extend(step::linear_cut(batch_pruned_k != 0, s.slot, from, s.pos));
            }
        }
        if !cuts.is_empty() {
            let cut_ans = mover.obey(Order::Cut { slots: cuts })?;
            check!(cut_ans == Answer::Done, "unexpected Cut answer: {cut_ans:?}");
        }
        if let Some(session) = joint_session.as_mut() {
            let s = &slots[0];
            let terminal = !length.active(s.cur_tok, s.emitted, target_limit);
            session.finish(batch_pruned_k, total_verify_rows, batch_emitted, terminal);
        }
        if targeted && args.rank == 0 {
            let end = slots[0].generated.len();
            replay_steps.push((end - batch_emitted, end, source, total_verify_rows, batch_accepted, tree_rows));
        }
        if targeted {
            spec_scores.retain_committed(slots[0].emitted)?;
        }
        let step_cut_ms = t_cut.elapsed().as_secs_f64() * 1000.0;
        if let Some(trace) = &mut step_trace {
            trace.push(trace::Step {
                timed: timed_started,
                end: slots[0].generated.len(),
                source,
                proposed: batch_proposed_k,
                accepted: batch_accepted,
                rows: total_verify_rows,
                prior_cold: prior_cold.unwrap(),
                inputs: trace::parts(&decode_work.parts),
                winners: trace::words(&local_frame[..total_verify_rows]),
                stats: local_stats.unwrap(),
            });
        }
        if timed_started {
            let elapsed = t_step.elapsed().as_secs_f64() * 1000.0;
            step_ms.push(elapsed);
            if args.rank == 0 && case_concurrency == 1 {
                proposals[source as usize].record(total_verify_rows, batch_accepted, batch_emitted, elapsed);
                if matches!(source, Proposal::Neural) {
                    chains.record(batch_proposed_k, kept_neural, batch_pruned_k, batch_accepted, same_first);
                    if let Some((drafts, cut)) = raw_neural {
                        audit_steps.push(audit::Step {
                            start: slots[0].generated.len() - batch_emitted,
                            drafts,
                            cut,
                            kept: kept_neural,
                            checked: batch_pruned_k,
                            accepted: batch_accepted,
                            hot: step_hot_experts,
                            cold: step_cold_experts,
                            proxy_us: step_nvme_us,
                            draft_us: (step_draft_ms * 1000.0).round() as u64,
                            step_us: (elapsed * 1000.0).round() as u64,
                        });
                    }
                }
            }
            draft_ms.push(step_draft_ms);
            draft_gpu_ms.push(step_draft_gpu_ms);
            verify_ms.push(step_verify_ms);
            cut_ms.push(step_cut_ms);
            timed_emitted += batch_emitted;
            timed_accepted += batch_accepted;
            timed_slot_steps += active_indices.len();
            timed_batches += 1;
            sum_proposed_k += batch_proposed_k;
            sum_pruned_k += batch_pruned_k;
            sum_hot_experts += u64::from(step_hot_experts);
            sum_cold_experts += u64::from(step_cold_experts);
            sum_nvme_us += step_nvme_us;
            sum_gpu_put_us += step_gpu_put_us;
        }
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();
    if let Some(trace) = step_trace {
        trace::report(args.rank, &eval_case.label, &trace, &slots[0].generated);
    }
    for step in &audit_steps {
        step.report(&eval_case.label, &slots[0].generated);
    }
    ctrl.barrier(400 + (case_idx as u32) * 100)?;

    // Optional live bit-exactness proof: reset slot 0 and replay slot 0's exact prompt at K=0,
    // asserting every speculative token matches K=0 greedy output 100% bit-for-bit on live GPUs!
    if (targeted || eval_case.verify_spec_vs_k0) && case_spec_k > 0 {
        timing_case(&eval_case.label, "k0");
        let all_slots: Vec<u32> = (0..case_concurrency as u32).collect();
        let reset_ans = mover.obey(Order::Reset { slots: all_slots })?;
        check!(reset_ans == Answer::Done, "unexpected Reset answer: {reset_ans:?}");
        let prompt0 = &slots[0].prompt;
        let chunks0 = PagedPrefill::plan_chunks(args.world_size, prompt0.len() as u32, args.max_rows)?;
        let mut k0_pool = PagePool::new(args.pages);
        let mut k0_tables: [Vec<u32>; 4] = Default::default();
        let mut k0_first: Option<u32> = None;
        for span in &chunks0 {
            let end = (span.start + span.len) as usize;
            k0_pool.ensure_for_tokens(&mut k0_tables, end)?;
            let chunk_work = Work {
                copies: Vec::new(),
                kind: if span.is_last { Kind::PromptEnd as u32 } else { Kind::Prompt as u32 },
                from: 0,
                to: LAYERS as u32,
                parts: vec![Rows {
                    slot: 0,
                    from: span.start,
                    tokens: prompt0[span.start as usize..end].to_vec(),
                    drafts: Vec::new(),
                    tables: k0_tables.clone(),
                    same: [0; 4],
                }],
            };
            let chunk_words = tables.write(&chunk_work);
            tables.follow(&chunk_words)?;
            let ans = mover.obey(Order::Run {
                as_many: false,
                as_shown: false,
                asked: vec![Asked { prompt: prompt0.len() as u32, sample }],
                work: chunk_words,
            })?;
            if span.is_last {
                k0_first = match ans {
                    Answer::Tokens(toks) => toks.first().copied().flatten(),
                    other => return Err(Error(format!("unexpected K=0 prefill Run answer: {other:?}"))),
                };
            }
        }
        let mut k0_tok = if args.rank == 0 {
            ctrl.broadcast_u32(k0_first.ok_or_else(|| Error::new("K=0 prefill produced no token"))?)?
        } else {
            ctrl.broadcast_u32(0)?
        };
        let mut k0_gen = vec![k0_tok];
        let mut k0_scores = replay::Scores::default();
        let mut k0_pos = prompt0.len() as u32;
        // Stop independently. Using the speculative length as a cap would hide
        // an early EOS when the two transcripts disagree.
        while length.active(k0_tok, k0_gen.len() - 1, total_decode) {
            k0_pool.ensure_for_tokens(&mut k0_tables, k0_pos as usize + 1)?;
            let w = Work {
                copies: Vec::new(),
                kind: Kind::Decode as u32,
                from: 0,
                to: LAYERS as u32,
                parts: vec![Rows {
                    slot: 0,
                    from: k0_pos,
                    tokens: vec![k0_tok],
                    drafts: Vec::new(),
                    tables: k0_tables.clone(),
                    same: [0; 4],
                }],
            };
            let words = tables.write(&w);
            tables.follow(&words)?;
            let ans = k0_scores.run(&mut mover, targeted, vec![Asked { prompt: 0, sample }], words)?;
            let local = match ans {
                Answer::Tokens(toks) => toks.first().copied().flatten(),
                other => return Err(Error(format!("unexpected K=0 decode answer: {other:?}"))),
            };
            let value = if args.rank == 0 {
                Some(local.ok_or_else(|| Error::new("K=0 decode produced no token"))?)
            } else {
                None
            };
            let replay = step_control.broadcast(&mut ctrl, &mover, Phase::Replay, value.as_slice())?;
            check!(replay.len() == 1, "invalid K=0 control frame");
            k0_tok = replay[0];
            k0_gen.push(k0_tok);
            k0_pos += 1;
        }
        ctrl.barrier(410 + (case_idx as u32) * 100)?;
        // Both ranks have the same broadcast winners. Fail together before the
        // next control operation, even if only rank 0 writes the transcript.
        let spec = &slots[0].generated;
        let decoded = (spec.len() - 1, k0_gen.len() - 1);
        // Both peers should have the same reduced winners, before the
        // rank-0 broadcast. Check once after replay, outside both decode loops.
        let peer_check = if targeted && args.world_size == 2 {
            let own = spec_scores.peer_frame(spec_first_local, &k0_scores, k0_first);
            let both = ctrl.allgather_words(args.rank, args.world_size, &own)?;
            let result = replay::check_peers(&eval_case.label, &both, spec, &k0_gen);
            if result.is_ok() && args.rank == 0 {
                println!("TP2_REPLAY_PEERS name={} status=PASS spec={} k0={}", eval_case.label, spec.len(), k0_gen.len());
            }
            result
        } else {
            Ok(())
        };
        let common = replay::common_inputs(spec, &k0_gen);
        if targeted && step_control.replay_layers {
            spec_scores.report_layers(&eval_case.label, args.rank, &k0_scores, decoded, common)?;
        }
        if targeted && args.rank == 0 {
            for (start, end, source, rows, accepted, tree_rows) in replay_steps {
                let path = tree_rows.map_or_else(String::new, |map| {
                    format!(" row_map={}", map.iter().map(usize::to_string).collect::<Vec<_>>().join(","))
                });
                println!(
                    "TP2_REPLAY_STEP name={} start={start} end_exclusive={end} source={source:?} rows={rows} accepted={accepted}{path}",
                    eval_case.label
                );
            }
            println!("TP2_REPLAY_IDS name={} length_policy={length_policy} spec={spec:?} k0={k0_gen:?}", eval_case.label);
            spec_scores.report(&eval_case.label, &k0_scores, decoded, common)?;
        }
        // Preserve the diagnostic IDs and layer reports on a peer mismatch.
        peer_check?;
        if spec != &k0_gen {
            let at = spec.iter().zip(&k0_gen).position(|(a, b)| a != b).unwrap_or(spec.len().min(k0_gen.len()));
            return Err(Error(format!(
                "SPEC VS K=0 MISMATCH! name={} zero_based_token={at} spec_id={:?} k0_id={:?} spec={spec:?} k0={k0_gen:?}",
                eval_case.label, spec.get(at), k0_gen.get(at)
            )));
        }
        if args.rank == 0 {
            println!("SPEC_EXACT_VS_K0 PASS ({}/{} tokens bit-exact) name={}", spec.len(), k0_gen.len(), eval_case.label);
        }
    }

    step_control.report(&eval_case.label);
    let gstats = mover.graph_stats().unwrap_or_default();
    if args.speedbench_session.is_some() {
        session_check.observe(eval_case.role, &slots[0].generated);
    }

    if args.rank == 0 && auxiliary {
        println!(
            "TP2_QUICK_AUX name={} prompt={} limit={} count={} prefill_s={prefill_secs:.5} decode_s={decode_secs:.5} tokens={:?}",
            eval_case.label, total_prefill_tokens, total_decode + 1, slots[0].generated.len(), slots[0].generated,
        );
    } else if args.rank == 0 {
        Proposals::report(&eval_case.label, &proposals);
        chains.report(&eval_case.label);
        let prefill_tok_s = total_prefill_tokens as f64 / prefill_secs.max(1e-9);
        let agg_tok_s = timed_emitted as f64 / decode_secs.max(1e-9);
        let per_stream_tok_s = agg_tok_s / case_concurrency as f64;
        if eval_case.label == "code" {
            suite_code_tok_s = Some(per_stream_tok_s);
        } else if eval_case.label == "prose" {
            suite_prose_tok_s = Some(per_stream_tok_s);
        }
        if args.speedbench_30 {
            if let Some(ref cat) = eval_case.category {
                sb30_by_cat.entry(cat.clone()).or_default().push(per_stream_tok_s);
                sb30_all.push(per_stream_tok_s);
                sb30_emitted += timed_emitted;
                sb30_eos += usize::from(length.eos() == Some(slots[0].cur_tok));
            }
        }
        let accepted_per_step = timed_accepted as f64 / timed_slot_steps.max(1) as f64;
        let emitted_per_step = timed_emitted as f64 / timed_slot_steps.max(1) as f64;
        let stats_of = |xs: &[f64]| -> (f64, f64, f64, f64) {
            if xs.is_empty() {
                return (0.0, 0.0, 0.0, 0.0);
            }
            let mut sorted = xs.to_vec();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let mean = xs.iter().sum::<f64>() / xs.len() as f64;
            (sorted[sorted.len() / 2], mean, sorted[0], *sorted.last().unwrap())
        };
        let (p50_ms, mean_ms, min_ms, max_ms) = stats_of(&step_ms);
        let (draft_p50_ms, draft_mean_ms, _, draft_max_ms) = stats_of(&draft_ms);
        let (draft_gpu_p50_ms, draft_gpu_mean_ms, _, draft_gpu_max_ms) = stats_of(&draft_gpu_ms);
        let (verify_p50_ms, verify_mean_ms, _, _) = stats_of(&verify_ms);
        let (_, cut_mean_ms, _, _) = stats_of(&cut_ms);
        let batches_f = timed_batches.max(1) as f64;
        let slot_steps_f = timed_slot_steps.max(1) as f64;
        let avg_hot_experts = sum_hot_experts as f64 / batches_f;
        let avg_cold_experts = sum_cold_experts as f64 / batches_f;
        let nvme_ms_mean = (sum_nvme_us as f64 / 1000.0) / batches_f;
        let gpu_put_ms_mean = (sum_gpu_put_us as f64 / 1000.0) / batches_f;
        let mean_proposed_k = sum_proposed_k as f64 / slot_steps_f;
        let mean_pruned_k = sum_pruned_k as f64 / slot_steps_f;
        let p_cold_ewma_q16 = slots[0].pld_ctrl.p_cold_ewma_q16();
        let (dg_c, dg_r, dg_cap, dg_e) = gstats.decode;
        let (rg_c, rg_r, rg_cap, rg_e) = gstats.draft;
        let prefill_gpu_ms_sum: f64 = prefill_chunk_stats.iter().map(|c| c.gpu_ms).sum();
        let prefill_nvme_ms_sum: f64 = prefill_chunk_stats.iter().map(|c| c.nvme_ms).sum();
        let prefill_put_ms_sum: f64 = prefill_chunk_stats.iter().map(|c| c.put_ms).sum();
        let prefill_cold_sum: u64 = prefill_chunk_stats.iter().map(|c| u64::from(c.cold)).sum();
        let prefill_pf_hits_sum: u64 = prefill_chunk_stats.iter().map(|c| u64::from(c.pf_hits)).sum();
        let chunks_detail: Vec<String> = prefill_chunk_stats
            .iter()
            .enumerate()
            .map(|(i, c)| {
                format!(
                    "c{i}:len={},ms={:.1},gpu={:.1},nvme={:.1},put={:.1},cold={}",
                    c.len, c.wall_ms, c.gpu_ms, c.nvme_ms, c.put_ms, c.cold
                )
            })
            .collect();
        println!(
            "PREFILL_BREAKDOWN preset={} chunks={} total_ms={:.1} gpu_ms={:.1} nvme_ms={:.1} put_ms={:.1} cold={} pf_hits={} [{}] pruned={} staged_hits={} direct_w2_layers={}",
            eval_case.label,
            prefill_chunk_stats.len(),
            prefill_secs * 1000.0,
            prefill_gpu_ms_sum,
            prefill_nvme_ms_sum,
            prefill_put_ms_sum,
            prefill_cold_sum,
            prefill_pf_hits_sum,
            chunks_detail.join("; "),
            prefill_chunk_stats.iter().map(|c| c.pruned).sum::<usize>(),
            prefill_chunk_stats.iter().map(|c| c.staged_hits).sum::<u32>(),
            prefill_chunk_stats.iter().map(|c| c.direct_w2_layers).sum::<u32>()
        );
        println!(
            "BENCH_RESULT world_size={} concurrency={} preset={} warmup_rounds={} prefill_len={} prefill_s={:.4} prefill_tok_s={:.2} \
             prefill_gpu_ms={:.1} prefill_nvme_ms={:.1} prefill_put_ms={:.1} \
             warmup_steps={} decode_steps={} decode_limit={} length_policy={length_policy} spec_k={} fixed_k={} spec_mode={} dead_rows={} dead_pruned={} sam_chained={} corpus={}/{} c1_tree={}/{}/{} \
             c1_joint={c1_joint} verify_batches={} accepted_per_step={:.2} emitted_per_step={emitted_per_step:.2} accepted_drafts={timed_accepted} emitted_tokens={timed_emitted} mean_proposed_k={:.2} mean_pruned_k={:.2} \
             decode_s={:.4} decode_tok_s={:.2} agg_tok_s={:.2} per_stream_tok_s={:.2} \
             step_ms_p50={:.2} step_ms_mean={:.2} step_ms_min={:.2} step_ms_max={:.2} \
             draft_ms_mean={:.2} draft_ms_p50={:.2} draft_ms_max={:.2} draft_gpu_mean={:.2} draft_gpu_p50={:.2} draft_gpu_max={:.2} verify_ms_mean={:.2} verify_ms_p50={:.2} cut_ms_mean={:.2} \
             avg_hot_experts={:.1} avg_cold_experts={:.1} nvme_ms_mean={:.2} gpu_put_ms_mean={:.2} \
             resumed_bytes={sum_resumed_bytes} pf_hits={sum_prefetch_hits} p_cold_ewma_q16={} decode_graphs={}/{}/{}/{} draft_graphs={}/{}/{}/{} tokens={:?}",
            args.world_size,
            case_concurrency,
            eval_case.label,
            args.warmup_rounds,
            total_prefill_tokens,
            prefill_secs,
            prefill_tok_s,
            prefill_gpu_ms_sum,
            prefill_nvme_ms_sum,
            prefill_put_ms_sum,
            args.warmup_steps,
            timed_emitted,
            eval_case.decode_steps,
            case_spec_k,
            case_fixed_k,
            args.spec_mode.as_str(),
            !args.no_dead_rows,
            dead_pruned_drafts,
            sam_chained_drafts,
            corpus_skips,
            corpus_chained_drafts,
            c1_tree_forks,
            c1_tree_alt_hits,
            c1_tree_multi_steps,
            timed_batches,
            accepted_per_step,
            mean_proposed_k,
            mean_pruned_k,
            decode_secs,
            agg_tok_s,
            agg_tok_s,
            per_stream_tok_s,
            p50_ms,
            mean_ms,
            min_ms,
            max_ms,
            draft_mean_ms,
            draft_p50_ms,
            draft_max_ms,
            draft_gpu_mean_ms,
            draft_gpu_p50_ms,
            draft_gpu_max_ms,
            verify_mean_ms,
            verify_p50_ms,
            cut_mean_ms,
            avg_hot_experts,
            avg_cold_experts,
            nvme_ms_mean,
            gpu_put_ms_mean,
            p_cold_ewma_q16,
            dg_c,
            dg_r,
            dg_cap,
            dg_e,
            rg_c,
            rg_r,
            rg_cap,
            rg_e,
            slots[0].generated
        );
        if eval_case.verify_golden {
            let check_len = slots[0].generated.len().min(GOLDEN_FRANCE_TOKENS.len());
            check!(
                slots[0].generated[..check_len] == GOLDEN_FRANCE_TOKENS[..check_len],
                "GOLDEN MISMATCH! expected {:?}, got {:?}",
                &GOLDEN_FRANCE_TOKENS[..check_len],
                &slots[0].generated[..check_len]
            );
            println!("GOLDEN_EXACT PASS ({check_len}/{} tokens bit-exact)", GOLDEN_FRANCE_TOKENS.len());
        }
    }

    if case_idx + 1 < eval_case_count {
        // Feed completed request's verified tokens into persistent `CorpusSam` & `SpecMemory` (strictly committed!).
        if !args.no_corpus_sam {
            for s in &slots {
                corpus_sam.append_turn_committed(&s.prompt);
                corpus_sam.append_committed(&s.generated);
                spec_memory.ingest_committed(&s.prompt);
                spec_memory.ingest_committed(&s.generated);
            }
        }
        let reset_slots: Vec<u32> = (0..case_concurrency as u32).collect();
        let rst = mover.obey(Order::Reset { slots: reset_slots })?;
        check!(rst == Answer::Done, "unexpected inter-case Reset answer: {rst:?}");
        ctrl.barrier(450 + (case_idx as u32) * 100)?;
    }
    }

    if args.rank == 0 && args.speedbench_session.is_some() {
        println!(
            "TP2_QUICK_SESSION transport=engine prefix_cache=false checks={} primes={} measured={} sentinels={}",
            if session_check.passed() { "PASS" } else { "FAIL" },
            session_check.primes, session_check.measured, session_check.sentinels,
        );
    }
    if args.speedbench_30 && args.speedbench_replay.is_none() && args.rank == 0
        && (args.speedbench_session.is_none() || session_check.passed())
    {
        let length_policy = length::Policy::for_case(args.speedbench_eos, true).label();
        let geomean_of = |xs: &[f64]| -> f64 {
            // Never silently exclude a prompt whose only output was prefill EOS.
            if args.speedbench_eos && xs.contains(&0.0) {
                return 0.0;
            }
            let valid: Vec<f64> = xs.iter().copied().filter(|&x| x > 0.0).collect();
            if valid.is_empty() {
                0.0
            } else {
                (valid.iter().map(|x| x.ln()).sum::<f64>() / valid.len() as f64).exp()
            }
        };
        let cat_gm = |k: &str| sb30_by_cat.get(k).map_or(0.0, |v| geomean_of(v));
        println!(
            "SPEEDBENCH_30_SUMMARY prompts={} code_tok_s={:.2} prose_tok_s={:.2} structured_tok_s={:.2} qa_tok_s={:.2} geomean_tok_s={:.2} golden_spec_exact=PASS \
             agentic_tok_s={:.2} longctx_tok_s={:.2} multilingual_tok_s={:.2} source={} warmup_steps={} decode_steps={} length_policy={length_policy} emitted_tokens={sb30_emitted} eos_prompts={sb30_eos}",
            sb30_all.len(),
            cat_gm("code"),
            cat_gm("prose"),
            cat_gm("structured"),
            cat_gm("qa"),
            geomean_of(&sb30_all),
            cat_gm("agentic"),
            cat_gm("longctx"),
            cat_gm("multilingual"),
            if args.speedbench_prompts.is_some() { "file" } else { "synthetic" },
            args.warmup_steps,
            args.decode_steps,
        );
    }

    if args.eval_suite && args.rank == 0 {
        let code_ts = suite_code_tok_s.unwrap_or(0.0);
        let prose_ts = suite_prose_tok_s.unwrap_or(0.0);
        let geomean = if code_ts > 0.0 && prose_ts > 0.0 { (code_ts * prose_ts).sqrt() } else { 0.0 };
        println!(
            "EVAL_SUITE_SUMMARY code_tok_s={:.2} prose_tok_s={:.2} geomean_tok_s={:.2} golden_spec_exact=PASS",
            code_ts, prose_ts, geomean
        );
    }

    let stop_ans = mover.obey(Order::Stop)?;
    check!(stop_ans == Answer::Done, "unexpected Stop answer: {stop_ans:?}");
    check!(
        args.speedbench_session.is_none() || session_check.passed(),
        "Quick session priming or sentinel mismatch, see TP2_QUICK_AUX"
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tp2_bench error: {error}");
            ExitCode::FAILURE
        }
    }
}
