//! Single-image MOSS-Image-SFT inference. All weights are read from the local snapshot.
mod dit;
mod ops;
mod qwen;
mod vae;

use anyhow::{Context, Result, ensure};
use candle::Tensor;
use clap::Parser;
use image::{ColorType, ImageFormat};
use mage_inference::noise::Noise;
use ops::Weights;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Render a prompt using a local OpenMOSS-Team/MOSS-Image-SFT snapshot")]
struct Args {
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value = "")]
    negative_prompt: String,
    #[arg(long)]
    seed: u32,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 1024)]
    width: usize,
    #[arg(long, default_value_t = 1024)]
    height: usize,
    #[arg(long, default_value_t = 50)]
    steps: usize,
    #[arg(long, default_value_t = 3.)]
    guidance: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    for size in [args.width, args.height] {
        ensure!((16..=4096).contains(&size) && size % 16 == 0,
            "width and height must be multiples of 16 from 16 to 4096");
    }
    ensure!((1..=1000).contains(&args.steps), "steps must be 1..=1000");
    ensure!(args.guidance.is_finite() && args.guidance >= 1., "guidance must be finite and >= 1");
    let weights = &args.weights;
    let (h, w) = (args.height / 16, args.width / 16);
    let mut prompts = vec![args.prompt.as_str()];
    if args.guidance > 1. { prompts.push(&args.negative_prompt); }
    eprintln!("Encoding {} prompt(s) with Qwen3.5", prompts.len());
    let contexts = qwen::encode(weights, &prompts).context("encoding prompts")?;
    let noise = Noise::new(args.seed).latent(128*h*w);
    let latents = Tensor::from_vec(noise, (128, h*w), &mage_inference::candle09::device()?)?.t()?.contiguous()?;
    let latents = {
        let model = Weights::load(&weights.join("transformer"), "diffusion_pytorch_model")?;
        dit::sample(&model, latents, &contexts, (h,w), args.steps, args.guidance, dit::Config::SFT)
            .context("sampling MOSS flow")?
    };
    eprintln!("Decoding FLUX.2 latents");
    let vae = Weights::load(&weights.join("vae"), "diffusion_pytorch_model")?;
    let rgb = vae::decode(&vae, &latents, h, w).context("decoding image")?;
    image::save_buffer_with_format(args.output, &rgb, args.width as u32, args.height as u32,
        ColorType::Rgb8, ImageFormat::Png)?;
    Ok(())
}
