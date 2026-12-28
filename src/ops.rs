use anyhow::{Context, Result, ensure};
use mage_inference::candle09::{self, Linear};
use std::sync::Mutex;
use candle::{DType, Tensor, safetensors::MmapedSafetensors};
use std::{collections::{BTreeMap, BTreeSet}, fs, path::Path};

/// Convert one weight at a time instead of keeping an FP32 copy of the snapshot in RAM.
pub struct Weights {
    tensors: MmapedSafetensors,
    packed: Mutex<BTreeMap<String, Linear>>,
}

impl Weights {
    pub fn load(dir: &Path, stem: &str) -> Result<Self> {
        let index = dir.join(format!("{stem}.safetensors.index.json"));
        let files = if index.exists() {
            #[derive(serde::Deserialize)]
            struct Index { weight_map: BTreeMap<String,String> }
            let index: Index = serde_json::from_slice(&fs::read(index)?)?;
            let names = index.weight_map.into_values().collect::<BTreeSet<_>>();
            let mut paths = vec![];
            for name in names {
                ensure!(Path::new(&name).file_name().and_then(|s| s.to_str()) == Some(&name)
                    && name.ends_with(".safetensors"), "invalid checkpoint shard name {name}");
                paths.push(dir.join(name));
            }
            paths
        } else { vec![dir.join(format!("{stem}.safetensors"))] };
        ensure!(!files.is_empty(), "empty weight index");
        // SAFETY: the local snapshot must not be modified while the model is running.
        let tensors = unsafe { MmapedSafetensors::multi(&files) }
            .with_context(|| format!("mapping {}", dir.display()))?;
        Ok(Self { tensors, packed: Mutex::default() })
    }
    pub fn get(&self, name: &str) -> Result<Tensor> {
        Ok(self.tensors.load(name, &candle09::device()?)?.to_dtype(DType::F32)?)
    }
    pub fn has(&self, name: &str) -> bool { self.tensors.get(name).is_ok() }
    pub fn embed(&self, name: &str, ids: &[u32]) -> Result<Tensor> {
        let t = self.tensors.get(name)?;
        let &[rows, dim] = t.shape() else { anyhow::bail!("invalid embedding matrix"); };
        let dtype = DType::try_from(t.dtype())?;
        let stride = dim * dtype.size_in_bytes();
        let mut bytes = Vec::with_capacity(stride * ids.len());
        for &id in ids {
            ensure!((id as usize) < rows, "token id {id} exceeds vocabulary");
            let start = id as usize * stride;
            bytes.extend_from_slice(&t.data()[start..start+stride]);
        }
        Ok(Tensor::from_raw_buffer(&bytes, dtype, &[ids.len(),dim], &candle09::device()?)?.to_dtype(DType::F32)?)
    }
    // Only the repeated DiT attention and FFN projections use this cache.
    pub fn project(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        if !candle09::enabled() { return self.linear(name, x); }
        let cached = self.packed.lock().unwrap().get(name).cloned();
        let op = match cached {
            Some(op) => op,
            None => {
                let bias = format!("{name}.bias");
                let bias = self.has(&bias).then(|| self.get(&bias)).transpose()?;
                let op = Linear::new(self.get(&format!("{name}.weight"))?, bias);
                if op.is_packed() {
                    self.packed.lock().unwrap().insert(name.to_owned(), op.clone());
                }
                op
            }
        };
        x.contiguous()?.apply(&op).with_context(|| format!("projecting {name}"))
    }
    pub fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let w = self.get(&format!("{name}.weight"))?;
        let bias = format!("{name}.bias");
        let bias = self.has(&bias).then(|| self.get(&bias)).transpose()?;
        x.contiguous()?.apply(&Linear::dense(w, bias)).with_context(|| format!("projecting {name}"))
    }
    pub fn norm(&self, name: &str, x: &Tensor, unit_offset: bool) -> Result<Tensor> {
        let w = self.get(&format!("{name}.weight"))?.flatten_all()?;
        let w = if unit_offset { (w + 1.)? } else { w };
        Ok(candle_nn::ops::rms_norm(&x.contiguous()?, &w, 1e-6)?)
    }
}

/// Inputs [tokens, heads, dim]. Chunking bounds memory for VAE and DiT attention.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    let scale = (q.dim(2)? as f64).sqrt().recip();
    let out = candle09::attention(&q.transpose(0,1)?, &k.transpose(0,1)?, &v.transpose(0,1)?, scale, None, causal)?;
    Ok(out.transpose(0,1)?.contiguous()?.flatten_from(1)?)
}

#[test]
fn checkpoint_projection() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tiny-openmoss");
    fs::create_dir_all(&dir)?;
    let device = candle09::device()?;
    let w = Tensor::new(&[[1f32, 2., 3.], [-1., 0., 1.]], &device)?;
    let stem = format!("projection-{}", std::process::id());
    let path = dir.join(format!("{stem}.safetensors"));
    w.save_safetensors("test.weight", &path)?;
    let weights = Weights::load(&dir, &stem)?;
    let x = Tensor::new(&[[2f32, 0., 1.], [1., 1., 1.]], &device)?;
    let y = weights.project("test", &x)?.to_vec2::<f32>()?;
    drop(weights);
    fs::remove_file(path)?;
    assert_eq!(y, [[5., -1.], [6., 0.]]);
    Ok(())
}
