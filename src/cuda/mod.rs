//! The CUDA engine: hand-written kernels (kernels/qwen.cu for inference, kernels/qwen_train.cu for training, shared
//! headers in kernels/*.cuh) and cuBLAS. core.rs holds the shared parts (matrices, steps, sampling, graphs), qwen/ the
//! Qwen model, inkling/ Inkling 2 Mini (kernels/inkling.cu), learn.rs what the trainer needs of cuBLAS and the LoRA arena.
pub mod core;
pub mod inkling;
pub mod learn;
pub mod qwen;
pub mod qwen4;
pub mod vmm;
