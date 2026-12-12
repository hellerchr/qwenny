// Compiles kernels/qwen.cu (per Qwen size) and kernels/inkling.cu to PTX, and kernels/qwen_train.cu (per size) three
// times each (bf16, f32 and f16 activations) (compute_86: JIT-compiled by the driver on the 3090 and newer GPUs).
use std::{env, fs, path::Path, path::PathBuf, process::Command, time::SystemTime};

/// `src` and the local headers it includes (`#include "x.cuh"`, beside it), recursively
fn sources(src: &Path, seen: &mut Vec<PathBuf>) {
    if seen.iter().any(|p| p == src) {
        return;
    }
    seen.push(src.to_path_buf());
    let dir = src.parent().unwrap_or(Path::new("."));
    for line in fs::read_to_string(src).unwrap_or_default().lines() {
        if let Some(inc) = line.trim().strip_prefix("#include \"").and_then(|r| r.split('"').next()) {
            sources(&dir.join(inc), seen);
        }
    }
}

/// `src` (with `defines`) to PTX `out` in OUT_DIR; skipped when `out` is newer than every source it includes and was
/// made with the same defines (a change to one kernel file recompiles only the outputs that include it)
fn ptx(src: &str, out: &str, defines: &[&str]) {
    println!("cargo:rerun-if-changed={src}");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join(out);
    let stamp = out.with_extension("defines");
    let mut deps = Vec::new();
    sources(Path::new(src), &mut deps);
    let mtime = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    let made = fs::metadata(&out).and_then(|m| m.modified()).ok();
    let same_defines = fs::read_to_string(&stamp).ok().as_deref() == Some(defines.join(" ").as_str());
    if made.is_some_and(|t| same_defines && deps.iter().all(|d| mtime(d) <= t)) {
        return;
    }
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".into());
    let ok = Command::new(&nvcc)
        .args(["--ptx", "-O3", "-arch=compute_86", "-lineinfo"])
        .args(defines)
        .arg(src)
        .arg("-o")
        .arg(&out)
        .status()
        .unwrap_or_else(|e| panic!("running {nvcc}: {e}"))
        .success();
    assert!(ok, "nvcc failed on {src}");
    fs::write(&stamp, defines.join(" ")).unwrap();
}

fn main() {
    println!("cargo:rerun-if-env-changed=NVCC");
    // backends: CUDA when its feature is on (never on macOS), MLX always on macOS and with the `mlx` feature
    println!("cargo::rustc-check-cfg=cfg(has_cuda, has_mlx, has_metal)");
    let macos = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    if env::var_os("CARGO_FEATURE_MLX").is_some() || macos {
        println!("cargo:rustc-cfg=has_mlx");
    }
    if macos {
        println!("cargo:rustc-cfg=has_metal");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none() || macos {
        return;
    }
    println!("cargo:rustc-cfg=has_cuda");
    println!("cargo:rerun-if-changed=kernels");
    ptx("kernels/inkling.cu", "inkling.ptx", &[]);
    ptx("kernels/qwen4.cu", "qwen4.ptx", &[]);
    for (size, model) in [("4b", &[][..]), ("27b", &["-DQWEN_27B"]), ("9b", &["-DQWEN_9B"])] {
        ptx("kernels/qwen.cu", &format!("qwen{size}.ptx"), model);
        for (act, activations) in [("bf16", &[][..]), ("f32", &["-DACT_F32"]), ("f16", &["-DACT_F16"])] {
            ptx("kernels/qwen_train.cu", &format!("qwen{size}_train_{act}.ptx"), &[model, activations].concat());
        }
    }
}
