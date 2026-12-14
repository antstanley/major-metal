//! Streaming mini-batch e-means. Each head trains on 16-token subblock sketches.
use crate::{Error, Result};
use major_metal_core::limits::*;
pub(crate) type Vector = [f32; 128];
#[derive(Clone)]
struct Center {
    mean: Vector,
    mass: f32,
}
#[derive(Clone)]
pub(crate) struct Emeans {
    centers: Vec<Center>,
    seen: u64,
    capacity: u64,
    k: usize,
}
impl Emeans {
    pub fn new(k: u32, pages: u64) -> Result<Self> {
        if k > EMEANS_CLUSTERS_MAX || pages > CONTEXT_TOKENS_MAX / SPARSE_PAGE_TOKENS {
            return Err(Error::Limit);
        }
        assert!(k <= 1024);
        assert!(pages <= 8192);
        Ok(Self {
            centers: vec![],
            k: k as usize,
            capacity: pages * 8,
            seen: 0,
        })
    }
    /// Assign the eight new subblocks, then update each touched center once.
    pub fn add(&mut self, points: &[Vector; 8]) -> Result<[u8; 16]> {
        if self.seen + 8 > self.capacity || self.k == 0 {
            return Err(Error::Limit);
        }
        let mut result = [0u8; 16];
        let mut assignments = [0; 8];
        for (i, x) in points.iter().enumerate() {
            let id = if self.centers.len() < self.k {
                self.centers.push(Center {
                    mean: *x,
                    mass: 1e-10,
                });
                self.centers.len() - 1
            } else {
                self.centers
                    .iter()
                    .enumerate()
                    .map(|(id, c)| {
                        let d = x
                            .iter()
                            .zip(c.mean)
                            .map(|(x, y)| (x - y) * (x - y))
                            .sum::<f32>();
                        (id, d)
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .ok_or(Error::InvalidConfig)?
                    .0
            };
            assignments[i] = id;
            result[2 * i..2 * i + 2].copy_from_slice(&u16::try_from(id)?.to_le_bytes());
        }
        let phase = std::f32::consts::PI * self.seen as f32 / self.capacity as f32;
        let alpha = (0.824
            * (self.k as f32).powf(-0.46)
            * 8f32.powf(0.9)
            * (self.capacity as f32).powf(-0.45))
        .min(1.)
            * (0.55 + 0.45 * phase.cos());
        for (id, c) in self.centers.iter_mut().enumerate() {
            c.mass *= 1. - alpha;
            for (&j, x) in assignments.iter().zip(points) {
                if j != id {
                    continue;
                }
                c.mass += alpha;
                let rate = alpha / c.mass;
                for (a, b) in c.mean.iter_mut().zip(x) {
                    *a += rate * (b - *a)
                }
            }
        }
        self.seen += 8;
        assert!(self.seen <= self.capacity);
        assert!(self.centers.len() <= self.k);
        Ok(result)
    }
    pub fn encode(&self, out: &mut Vec<u8>) {
        let start = out.len();
        for c in &self.centers {
            out.extend(c.mean.iter().flat_map(|x| x.to_le_bytes()))
        }
        out.resize(start + 512 * self.k, 0);
        assert!(self.centers.len() <= self.k);
        assert_eq!(out.len() - start, 512 * self.k);
    }
}
