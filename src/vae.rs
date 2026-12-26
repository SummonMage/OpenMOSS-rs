//! Decoder half of the bundled AutoencoderKLFlux2.
use crate::ops::{Weights, attention};
use anyhow::{Result, ensure};
use candle::{Module, Tensor};
use candle_nn::GroupNorm;

fn conv(w:&Weights,p:&str,x:&Tensor) -> Result<Tensor> {
    let kernel = w.get(&format!("{p}.weight"))?;
    let bias = w.get(&format!("{p}.bias"))?.reshape((1,(),1,1))?;
    Ok(x.conv2d(&kernel,kernel.dim(2)?/2,1,1,1)?.broadcast_add(&bias)?)
}

fn norm(w:&Weights,p:&str,x:&Tensor) -> Result<Tensor> {
    let weight = w.get(&format!("{p}.weight"))?;
    let bias = w.get(&format!("{p}.bias"))?;
    Ok(GroupNorm::new(weight,bias,x.dim(1)?,32,1e-6)?.forward(x)?)
}

fn residual(w:&Weights,p:&str,x:&Tensor) -> Result<Tensor> {
    let y = norm(w,&format!("{p}.norm1"),x)?.silu()?;
    let y = conv(w,&format!("{p}.conv1"),&y)?;
    let y = norm(w,&format!("{p}.norm2"),&y)?.silu()?;
    let y = conv(w,&format!("{p}.conv2"),&y)?;
    if x.dim(1)? != y.dim(1)? {
        Ok((conv(w,&format!("{p}.conv_shortcut"),x)? + y)?)
    } else { Ok((x+y)?) }
}

fn mid_attention(w:&Weights,x:&Tensor) -> Result<Tensor> {
    let p = "decoder.mid_block.attentions.0";
    let (_,c,h,width) = x.dims4()?;
    let y = norm(w,&format!("{p}.group_norm"),x)?.reshape((c,h*width))?.t()?.contiguous()?;
    let proj = |name| -> Result<Tensor> { Ok(w.linear(&format!("{p}.to_{name}"),&y)?.unsqueeze(1)?) };
    let y = attention(&proj("q")?,&proj("k")?,&proj("v")?,false)?;
    let y = w.linear(&format!("{p}.to_out.0"),&y)?.t()?.contiguous()?.reshape((1,c,h,width))?;
    Ok((x+y)?)
}

fn unpack(x:&Tensor,h:usize,w:usize) -> Result<Tensor> {
    let (n,c) = x.dims2()?;
    ensure!(n==h*w && c.is_multiple_of(4),"invalid FLUX.2 latent shape");
    Ok(x.t()?.contiguous()?.reshape((c/4,2,2,h,w))?.permute((0,3,1,4,2))?.contiguous()?.reshape((1,c/4,h*2,w*2))?)
}

pub fn decode(w:&Weights,x:&Tensor,h:usize,width:usize) -> Result<Vec<u8>> {
    let stddev = (w.get("bn.running_var")?+1e-4)?.sqrt()?;
    let z = x.broadcast_mul(&stddev)?.broadcast_add(&w.get("bn.running_mean")?)?;
    let z = conv(w,"post_quant_conv",&unpack(&z,h,width)?)?;
    let z = conv(w,"decoder.conv_in",&z)?;
    let z = residual(w,"decoder.mid_block.resnets.0",&z)?;
    let z = mid_attention(w,&z)?;
    let mut x = residual(w,"decoder.mid_block.resnets.1",&z)?;
    for i in 0..4 {
        let p = format!("decoder.up_blocks.{i}");
        for j in 0..3 { x = residual(w,&format!("{p}.resnets.{j}"),&x)?; }
        if i<3 {
            x = x.upsample_nearest2d(x.dim(2)?*2,x.dim(3)?*2)?;
            x = conv(w,&format!("{p}.upsamplers.0.conv"),&x)?;
        }
    }
    let x = norm(w,"decoder.conv_norm_out",&x)?.silu()?;
    let rgb = conv(w,"decoder.conv_out",&x)?.permute((0,2,3,1))?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
    ensure!(rgb.iter().all(|x| x.is_finite()),"decoder produced non-finite pixels");
    Ok(rgb.into_iter().map(|x| ((x+1.)*127.5).round_ties_even() as u8).collect())
}

#[test]
fn packed_subpixels_are_channel_first() -> Result<()> {
    let packed = Tensor::from_vec((0..8).map(|x|x as f32).collect(),(2,4),&candle::Device::Cpu)?;
    let image = unpack(&packed,1,2)?;
    assert_eq!(image.dims(),&[1,1,2,4]);
    assert_eq!(image.flatten_all()?.to_vec1::<f32>()?,[0.,1.,4.,5.,2.,3.,6.,7.]);
    Ok(())
}
