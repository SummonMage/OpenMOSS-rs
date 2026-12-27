//! Text-only Qwen3.5 forward: no padding, generation or KV cache.
use crate::ops::{Weights, attention};
use mage_inference::candle09::matmul;
use anyhow::{Context, Result, ensure};
use candle::{DType, Tensor};
use std::path::Path;
use tokenizers::Tokenizer;

pub fn encode(root: &Path, prompts: &[&str]) -> Result<Vec<Tensor>> {
    let tok_file = root.join("tokenizer/tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_file).map_err(anyhow::Error::from_boxed)
        .with_context(|| format!("opening {}", tok_file.display()))?;
    let weights = Weights::load(&root.join("text_encoder"), "model")?;
    prompts.iter().map(|p| {
        let chat = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",p.trim());
        let encoding = tokenizer.encode(chat, false).map_err(anyhow::Error::from_boxed)?;
        let ids = encoding.get_ids();
        ensure!(!ids.is_empty(), "empty tokenization");
        forward(&weights, &ids[..ids.len().min(4096)], 32, 256)
    }).collect()
}

pub fn forward(w: &Weights, ids: &[u32], layers: usize, head_dim: usize) -> Result<Tensor> {
    let mut x = w.embed("language_model.embed_tokens.weight",ids)?;
    for i in 0..layers {
        let p = format!("language_model.layers.{i}");
        let y = w.norm(&format!("{p}.input_layernorm"),&x,true)?;
        let attn = if (i+1)%4 == 0 {
            full(w,&format!("{p}.self_attn"),&y,head_dim)?
        } else {
            delta(w,&format!("{p}.linear_attn"),&y)?
        };
        x = (x + attn)?;
        let y = w.norm(&format!("{p}.post_attention_layernorm"),&x,true)?;
        let up = w.linear(&format!("{p}.mlp.up_proj"),&y)?;
        let gate = w.linear(&format!("{p}.mlp.gate_proj"),&y)?.silu()?;
        x = (x + w.linear(&format!("{p}.mlp.down_proj"), &(up*gate)?)?)?;
    }
    w.norm("language_model.norm",&x,true)
}

fn repeat_heads(x: &Tensor, heads: usize) -> Result<Tensor> {
    let (n,h,d) = x.dims3()?;
    ensure!(h>0 && heads.is_multiple_of(h),"inconsistent grouped query heads");
    Ok(x.unsqueeze(2)?.broadcast_as((n,h,heads/h,d))?.contiguous()?.reshape((n,heads,d))?)
}

// With text-only inputs all three mRoPE position axes are identical.
fn rotate(x: &Tensor) -> Result<Tensor> {
    let (n,_,d) = x.dims3()?;
    let half = d/8;
    let angles: Vec<_> = (0..n).flat_map(|i| (0..half).map(move |j|
        i as f32 * 1e7_f32.powf(-(j as f32)/half as f32))).collect();
    let angles = Tensor::from_vec(angles,(n,1,half),x.device())?;
    let (c,s) = (angles.cos()?,angles.sin()?);
    let (a,b) = (x.narrow(2,0,half)?,x.narrow(2,half,half)?);
    let left = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;
    let right = (b.broadcast_mul(&c)? + a.broadcast_mul(&s)?)?;
    Ok(Tensor::cat(&[left,right,x.narrow(2,2*half,d-2*half)?],2)?)
}

fn full(w: &Weights, p: &str, x: &Tensor, d: usize) -> Result<Tensor> {
    let n = x.dim(0)?;
    let linear = |name| w.linear(&format!("{p}.{name}_proj"),x);
    let qg = linear("q")?.reshape((n,(),2*d))?;
    let heads = qg.dim(1)?;
    let q = w.norm(&format!("{p}.q_norm"),&qg.narrow(2,0,d)?,true)?;
    let gate = candle_nn::ops::sigmoid(&qg.narrow(2,d,d)?.contiguous()?.reshape((n,heads*d))?)?;
    let k = w.norm(&format!("{p}.k_norm"),&linear("k")?.reshape((n,(),d))?,true)?;
    let v = linear("v")?.reshape((n,(),d))?;
    let y = attention(&rotate(&q)?, &repeat_heads(&rotate(&k)?,heads)?, &repeat_heads(&v,heads)?, true)?;
    w.linear(&format!("{p}.o_proj"), &(gate*y)?)
}

fn delta(w: &Weights, p: &str, x: &Tensor) -> Result<Tensor> {
    let linear = |name| w.linear(&format!("{p}.in_proj_{name}"),x);
    let a = linear("a")?.broadcast_add(&w.get(&format!("{p}.dt_bias"))?)?;
    let beta = candle_nn::ops::sigmoid(&linear("b")?)?;
    let z = linear("z")?;
    let (n,h) = a.dims2()?;
    let vd = z.dim(1)?;
    ensure!(h>0 && vd.is_multiple_of(h),"invalid delta heads");
    let d = vd/h;
    let decay = a.to_vec2::<f32>()?;
    let rate = w.get(&format!("{p}.A_log"))?.exp()?.to_vec1::<f32>()?;
    ensure!(rate.len()==h,"invalid delta decay weights");
    let decay: Vec<_> = decay.iter().flat_map(|row| row.iter().zip(&rate).map(|(&a,&rate)| {
        let softplus = a.max(0.) + (-a.abs()).exp().ln_1p();
        (-rate*softplus).exp()
    })).collect();
    let decay = Tensor::from_vec(decay,(n,h,1,1),x.device())?;
    let kernel = w.get(&format!("{p}.conv1d.weight"))?.squeeze(1)?;
    let (channels,taps) = kernel.dims2()?;
    let qkv = linear("qkv")?.pad_with_zeros(0,taps-1,0)?;
    let mut mixed = Tensor::zeros((n,channels),DType::F32,x.device())?;
    for tap in 0..taps {
        mixed = (mixed + qkv.narrow(0,tap,n)?.broadcast_mul(&kernel.narrow(1,tap,1)?.t()?)?)?;
    }
    let mixed = mixed.silu()?;
    ensure!(channels>vd && (channels-vd).is_multiple_of(2*d),"invalid QKV projection");
    let kd = (channels-vd)/2;
    let keys = |offset| -> Result<Tensor> {
        let v = mixed.narrow(1,offset,kd)?.contiguous()?.reshape((n,(),d))?;
        let norm = (v.sqr()?.sum_keepdim(2)? + 1e-6)?.sqrt()?;
        repeat_heads(&v.broadcast_div(&norm)?,h)
    };
    let q = (keys(0)? / (d as f64).sqrt())?;
    let k = keys(kd)?;
    let v = mixed.narrow(1,2*kd,vd)?.contiguous()?.reshape((n,h,d))?;
    let y = recurrent(&q,&k,&v,&beta,&decay)?;
    let y = w.norm(&format!("{p}.norm"),&y,false)?.reshape((n,vd))?;
    w.linear(&format!("{p}.out_proj"), &(y*z.silu()?)?)
}

fn recurrent(q: &Tensor, k: &Tensor, v: &Tensor, beta: &Tensor, decay: &Tensor) -> Result<Tensor> {
    let (n,h,d) = q.dims3()?;
    let mut state = Tensor::zeros((h,d,d),DType::F32,q.device())?;
    let mut outputs = Vec::with_capacity(n);
    for i in 0..n {
        state = state.broadcast_mul(&decay.get(i)?)?;
        let ki = k.get(i)?.unsqueeze(1)?;
        let memory = matmul(&ki, &state)?.squeeze(1)?;
        let update = (v.get(i)? - memory)?.broadcast_mul(&beta.get(i)?.unsqueeze(1)?)?;
        state = (state + matmul(&ki.transpose(1,2)?, &update.unsqueeze(1)?)?)?;
        outputs.push(matmul(&q.get(i)?.unsqueeze(1)?, &state)?.squeeze(1)?);
    }
    Ok(Tensor::stack(&outputs,0)?)
}

#[test]
fn recurrence_decays_then_corrects_memory() -> Result<()> {
    let col = |values| Tensor::from_vec(values,(2,1,1),&candle::Device::Cpu);
    let ones = col(vec![1f32,1.])?;
    let out = recurrent(&ones,&ones,&col(vec![4.,3.])?,
        &col(vec![0.5,0.5])?.reshape((2,1))?,&col(vec![1.,0.5])?.unsqueeze(3)?)?;
    assert_eq!(out.flatten_all()?.to_vec1::<f32>()?,vec![2.,2.]);
    Ok(())
}
