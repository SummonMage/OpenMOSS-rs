//! MOSS-Image-SFT joint text/image transformer and V2 nearest-grid Euler sampler.
use crate::ops::{Weights, attention};
use anyhow::{Result, ensure};
use candle::Tensor;

#[derive(Clone,Copy)]
pub struct Config {
    pub heads: usize,
    pub depth: usize,
    pub freq_dim: usize,
}
impl Config {
    pub const SFT: Self = Self { heads:24, depth:42, freq_dim:256 };
}

struct Rope { sin: Tensor, cos: Tensor }
impl Rope {
    fn new(h:usize,w:usize,n:usize,d:usize) -> Result<Self> {
        ensure!(d>0 && d.is_multiple_of(8),"bad MOSS head dimension");
        let bands = d/8;
        let mut phase = Vec::with_capacity((n+h*w)*4*bands);
        for i in 0..(h*w+n) {
            let coords = if i<h*w {
                [0.,n as f32,(i/w) as f32-(h-1) as f32/2.,(i%w) as f32-(w-1) as f32/2.]
            } else { [0.,(i-h*w) as f32,0.,0.] };
            for x in coords {
                for j in 0..bands { phase.push(x / 10000f32.powf(j as f32/bands as f32)); }
            }
        }
        let phase = Tensor::from_vec(phase,(n+h*w,1,d/2),&mage_inference::candle09::device()?)?;
        Ok(Self{sin:phase.sin()?,cos:phase.cos()?})
    }
    fn apply(&self,x:&Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let start = self.sin.dim(0)? - n;
        let sin = self.sin.narrow(0,start,n)?;
        let cos = self.cos.narrow(0,start,n)?;
        let v = x.chunk(2,2)?;
        let a = (v[0].broadcast_mul(&cos)? - v[1].broadcast_mul(&sin)?)?;
        let b = (v[1].broadcast_mul(&cos)? + v[0].broadcast_mul(&sin)?)?;
        Ok(Tensor::cat(&[a,b],2)?)
    }
}

fn situ(hidden:&Tensor, gate:&Tensor) -> Result<Tensor> {
    let g = ((gate/4.)?.tanh()? * 4.)?;
    let h = ((hidden/25.)?.tanh()? * 25.)?;
    Ok(((g*candle_nn::ops::sigmoid(gate)?)? * h)?)
}

fn modulate(x:&Tensor, shift:&Tensor, scale:&Tensor) -> Result<Tensor> {
    Ok(x.broadcast_mul(&(scale+1.)?)?.broadcast_add(shift)?)
}

struct Context { text: Tensor, rope: Rope, heads: usize }
impl Context {
    fn new(w:&Weights, input:&Tensor, grid:(usize,usize), heads:usize) -> Result<Self> {
        let x = w.linear("text_embedder.proj",input)?;
        let (n,dim) = x.dims2()?;
        let rope = Rope::new(grid.0,grid.1,n,dim/heads)?;
        let mut ctx = Self{text:x,rope,heads};
        for i in 0..2 {
            let p = format!("text_embedder.blocks.{i}");
            let norm = w.norm(&format!("{p}.norm1"),&ctx.text,false)?;
            let qkv = w.linear(&format!("{p}.qkv"),&norm)?.chunk(3,1)?;
            let y = ctx.attend(w,&p,&qkv)?;
            let x = (&ctx.text + w.linear(&format!("{p}.proj"),&y)?)?;
            let y = w.norm(&format!("{p}.norm2"),&x,false)?;
            let hidden = w.linear(&format!("{p}.ffn_up"),&y)?;
            let gate = w.linear(&format!("{p}.ffn_gate"),&y)?;
            ctx.text = (x + w.linear(&format!("{p}.ffn_down"),&situ(&hidden,&gate)?)?)?;
        }
        Ok(ctx)
    }
    fn attend(&self,w:&Weights,p:&str,qkv:&[Tensor]) -> Result<Tensor> {
        let n = qkv[0].dim(0)?;
        let split = |t:&Tensor| t.contiguous()?.reshape((n,self.heads,()));
        let q = w.norm(&format!("{p}.q_norm"),&split(&qkv[0])?,false)?;
        let k = w.norm(&format!("{p}.k_norm"),&split(&qkv[1])?,false)?;
        attention(&self.rope.apply(&q)?,&self.rope.apply(&k)?,&split(&qkv[2])?,false)
    }
    fn velocity(&self,w:&Weights,video:&Tensor,mods:&[Tensor],head:&[Tensor],depth:usize) -> Result<Tensor> {
        let mut x = Tensor::cat(&[video,&self.text],0)?;
        for i in 0..depth {
            let p = format!("layers.{i}");
            let proj = |name:&str,t:&Tensor| w.project(&format!("{p}.proj.{name}"),t);
            let y = modulate(&w.norm(&format!("{p}.norm1"),&x,false)?,&mods[0],&mods[1])?;
            let y = self.attend(w,&p,&[proj("q",&y)?,proj("k",&y)?,proj("v",&y)?])?;
            x = (x + proj("o",&y)?.broadcast_mul(&mods[2])?)?;
            let y = modulate(&w.norm(&format!("{p}.norm2"),&x,false)?,&mods[3],&mods[4])?;
            let pair = proj("ffn_up_gate",&y)?.chunk(2,1)?;
            x = (x + proj("ffn_down",&situ(&pair[0],&pair[1])?)?.broadcast_mul(&mods[5])?)?;
        }
        let image = w.norm("final_norm_video",&x.narrow(0,0,video.dim(0)?)?,false)?;
        w.linear("final_linear_video", &modulate(&image,&head[0],&head[1])?)
    }
}

// Training shift is 1, so the training grid is simply 1..=1000 divided by 1000.
fn schedule(steps:usize) -> Vec<f32> {
    let mut sigmas = Vec::new();
    let lower = 5f32/1004.;
    for i in 0..steps {
        let t = i as f32 / (steps-1).max(1) as f32;
        let value = (1.-t) + lower*t;
        let sigma = 5.*value/(1.+4.*value);
        let tick = (sigma*1000. - 0.5).ceil().clamp(1.,1000.);
        sigmas.push(tick/1000.);
    }
    sigmas.dedup();
    sigmas.push(0.);
    sigmas
}

pub fn sample(w:&Weights,mut x:Tensor,contexts:&[Tensor],grid:(usize,usize),steps:usize,guidance:f64,cfg:Config) -> Result<Tensor> {
    let ctx = contexts.iter().map(|t| Context::new(w,t,grid,cfg.heads)).collect::<Result<Vec<_>>>()?;
    let sigmas = schedule(steps);
    for (i,pair) in sigmas.windows(2).enumerate() {
        eprintln!("Euler step {}/{}", i+1,sigmas.len()-1);
        let timestep = (pair[0]*1000.) as f64;
        let half = cfg.freq_dim/2;
        let phase = (0..half).map(|j| timestep * 10000f64.powf(-(j as f64)/half as f64));
        let freq: Vec<_> = phase.clone().map(|x|x.cos() as f32).chain(phase.map(|x|x.sin() as f32)).collect();
        let freq = Tensor::from_vec(freq,(1,cfg.freq_dim),x.device())?;
        let time = w.linear("time_embedding.2",&w.linear("time_embedding.0",&freq)?.silu()?)?;
        let mods = w.linear("shared_block_modulation",&time)?.chunk(6,1)?;
        let head = w.linear("video_head_modulation",&time)?.chunk(2,1)?;
        let video = w.linear("video_embedder",&x)?;
        let positive = ctx[0].velocity(w,&video,&mods,&head,cfg.depth)?;
        let velocity = if let Some(negative) = ctx.get(1) {
            let uncond = negative.velocity(w,&video,&mods,&head,cfg.depth)?;
            (&uncond + ((positive - &uncond)? * guidance)?)?
        } else { positive };
        x = (x + (velocity * f64::from(pair[1]-pair[0]))?)?;
    }
    Ok(x)
}

#[test]
fn shifted_grid_snaps_and_deduplicates() {
    assert_eq!(schedule(1),[1.,0.]);
    assert_eq!(schedule(3),[1.,0.835,0.024,0.]);
    assert!(schedule(1000).windows(2).all(|x|x[0]>x[1]));
}
