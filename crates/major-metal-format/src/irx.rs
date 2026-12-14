//! Deterministic IRX1 codec. See page 05 for field order and integrity coverage.
use crate::{Error, Result, cursor::Cursor, ikv::digest};
use major_metal_core::{limits::*, *};
use std::collections::{BTreeMap, HashSet};
pub const IRX_BYTES_MAX: u64 = 128 * MIB;
pub const CHUNKS_MAX: usize = 65536;
pub const ITEMS_MAX: usize = 1048576;
pub const TOTAL_POSTINGS_MAX: usize = 8388608;
pub const STRING_BYTES_MAX: usize = 4096;
const HEADER: u64 = 84;
const MAGIC: &[u8; 8] = b"IRX1\0\0\0\0";

#[derive(Debug)]
pub struct RouterIndexHeader {
    pub id: IndexId,
    pub corpus_label: String,
    pub chunk_count: u32,
    pub note_count: u32,
    pub region_count: u32,
    pub term_count: u32,
    pub index_blake3: [u8; 32],
    pub chunk_blake3: Vec<[u8; 32]>,
}
#[derive(Debug, Clone)]
pub struct Chunk {
    pub label: String,
    pub file: String,
    pub digest: [u8; 32],
}
#[derive(Debug)]
pub struct Note {
    pub filename: String,
    pub chunk: u32,
}
#[derive(Debug)]
pub struct Region {
    pub note: u32,
    pub len: u32,
    pub hub_target: Option<u32>,
}
#[derive(Default, Debug)]
pub struct Tables {
    pub chunks: Vec<Chunk>,
    pub notes: Vec<Note>,
    pub regions: Vec<Region>,
    pub postings: BTreeMap<String, Vec<(u32, u16)>>,
}
#[derive(Debug)]
pub struct RouterIndex {
    pub header: RouterIndexHeader,
    pub tables: Tables,
    pub average: f32,
}
fn valid(s: &str) -> Result<()> {
    if s.len() > STRING_BYTES_MAX || s.trim().is_empty() || s.contains('\0') {
        return Err(Error::Encoding);
    }
    assert!(!s.is_empty());
    assert!(s.is_char_boundary(s.len()));
    Ok(())
}
fn string(c: &mut Cursor<'_>) -> Result<String> {
    let n = c.u32()? as usize;
    if n > STRING_BYTES_MAX {
        return Err(Error::Limit);
    }
    let s = str::from_utf8(c.take(n as u64)?).map_err(|_| Error::Encoding)?;
    valid(s)?;
    Ok(s.into())
}
fn check_count(n: usize, max: usize) -> Result<u32> {
    if !(1..=max).contains(&n) {
        return Err(Error::Limit);
    }
    Ok(u32::try_from(n)?)
}
fn put(v: &mut Vec<u8>, s: &str) -> Result<()> {
    valid(s)?;
    if (v.len() + s.len() + 4) as u64 > IRX_BYTES_MAX {
        return Err(Error::Limit);
    }
    v.extend_from_slice(&u32::try_from(s.len())?.to_le_bytes());
    v.extend_from_slice(s.as_bytes());
    Ok(())
}
fn count_bounds(counts: [u32; 4], size: u64) -> Result<()> {
    let [chunks, notes, regions, terms] = counts;
    check_count(chunks as usize, CHUNKS_MAX)?;
    for n in [notes, regions, terms] {
        check_count(n as usize, ITEMS_MAX)?;
    }
    let min = 5
        + 42 * u64::from(chunks)
        + 9 * u64::from(notes)
        + 12 * u64::from(regions)
        + 15 * u64::from(terms);
    if min > size || size > IRX_BYTES_MAX - HEADER {
        return Err(Error::Limit);
    }
    assert!(chunks > 0);
    assert!(size >= min);
    Ok(())
}
impl Tables {
    pub fn encode(&self, label: &str) -> Result<Vec<u8>> {
        let counts = [
            check_count(self.chunks.len(), CHUNKS_MAX)?,
            check_count(self.notes.len(), ITEMS_MAX)?,
            check_count(self.regions.len(), ITEMS_MAX)?,
            check_count(self.postings.len(), ITEMS_MAX)?,
        ];
        let mut p = Vec::new();
        put(&mut p, label)?;
        for c in &self.chunks {
            put(&mut p, &c.label)?;
            put(&mut p, &c.file)?;
            p.extend_from_slice(&c.digest);
        }
        for n in &self.notes {
            put(&mut p, &n.filename)?;
            p.extend_from_slice(&n.chunk.to_le_bytes());
        }
        for r in &self.regions {
            for v in [r.note, r.len, r.hub_target.unwrap_or(u32::MAX)] {
                p.extend_from_slice(&v.to_le_bytes())
            }
        }
        let mut total = 0;
        for (term, list) in &self.postings {
            put(&mut p, term)?;
            let count = check_count(list.len(), ITEMS_MAX)?;
            total += list.len();
            if total > TOTAL_POSTINGS_MAX
                || (p.len() + 4 + 6 * list.len()) as u64 > IRX_BYTES_MAX - HEADER
            {
                return Err(Error::Limit);
            }
            p.extend_from_slice(&count.to_le_bytes());
            for (id, tf) in list {
                p.extend_from_slice(&id.to_le_bytes());
                p.extend_from_slice(&tf.to_le_bytes())
            }
        }
        count_bounds(counts, p.len() as u64)?;
        let mut out = MAGIC.to_vec();
        for x in
            [IRX_VERSION_REQUIRED]
                .into_iter()
                .chain(counts)
                .chain([0, 0, self.avg().to_bits(), 0])
        {
            out.extend_from_slice(&x.to_le_bytes())
        }
        out.extend_from_slice(&(p.len() as u64).to_le_bytes());
        out.extend_from_slice(&digest(&p));
        assert_eq!(out.len() as u64, HEADER);
        out.append(&mut p);
        RouterIndex::load(&out)?;
        assert!(out.len() as u64 <= IRX_BYTES_MAX);
        Ok(out)
    }
    fn avg(&self) -> f32 {
        self.regions.iter().map(|r| u64::from(r.len)).sum::<u64>() as f32
            / self.regions.len() as f32
    }
    fn records(&mut self, c: &mut Cursor<'_>, counts: [u32; 4]) -> Result<()> {
        let [chunks, notes, regions, _] = counts;
        let mut labels = HashSet::new();
        let mut files = HashSet::new();
        for _ in 0..chunks {
            let (label, file) = (string(c)?, string(c)?);
            let digest = c.bytes()?;
            if !file.ends_with(".ikv") || file.contains(['/', '\\']) || digest == [0; 32] {
                return Err(Error::Provenance);
            }
            if !labels.insert(label.clone()) || !files.insert(file.clone()) {
                return Err(Error::Duplicate);
            }
            self.chunks.push(Chunk {
                label,
                file,
                digest,
            });
        }
        for _ in 0..notes {
            let filename = string(c)?;
            let chunk = c.u32()?;
            if chunk >= chunks {
                return Err(Error::Geometry);
            }
            self.notes.push(Note { filename, chunk });
        }
        for _ in 0..regions {
            let (note, len, hub) = (c.u32()?, c.u32()?, c.u32()?);
            if note >= notes
                || len == 0
                || len > ROUTER_PASSAGE_CHARS_MAX
                || hub != u32::MAX && hub >= notes
            {
                return Err(Error::Geometry);
            }
            self.regions.push(Region {
                note,
                len,
                hub_target: (hub != u32::MAX).then_some(hub),
            });
        }
        assert_eq!(self.chunks.len(), chunks as usize);
        assert_eq!(self.notes.len(), notes as usize);
        Ok(())
    }
    fn terms(&mut self, c: &mut Cursor<'_>, terms: u32) -> Result<()> {
        let mut total = 0;
        for _ in 0..terms {
            let term = string(c)?;
            if self
                .postings
                .last_key_value()
                .is_some_and(|(k, _)| k >= &term)
            {
                return Err(Error::Duplicate);
            }
            let n = c.u32()? as usize;
            total += n;
            if n == 0
                || total > TOTAL_POSTINGS_MAX
                || n > self.regions.len()
                || c.at + 6 * n as u64 > c.data.len() as u64
            {
                return Err(Error::Limit);
            }
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                let i = c.u32()?;
                let tf = u16::from_le_bytes(c.bytes()?);
                if i as usize >= self.regions.len()
                    || tf == 0
                    || list.last().is_some_and(|&(j, _)| j >= i)
                {
                    return Err(Error::Geometry);
                }
                list.push((i, tf));
            }
            self.postings.insert(term, list);
        }
        assert_eq!(self.postings.len(), terms as usize);
        assert!(total >= terms as usize);
        Ok(())
    }
}
impl RouterIndex {
    pub fn load(bytes: &[u8]) -> Result<Self> {
        let mut c = Cursor { data: bytes, at: 0 };
        if c.take(8)? != MAGIC {
            return Err(Error::Magic);
        }
        if c.u32()? != IRX_VERSION_REQUIRED {
            return Err(Error::Version);
        }
        let counts = [c.u32()?, c.u32()?, c.u32()?, c.u32()?];
        if c.u64()? != 0 {
            return Err(Error::Version);
        }
        let average = f32::from_bits(c.u32()?);
        if c.u32()? != 0 {
            return Err(Error::Version);
        }
        let size = c.u64()?;
        count_bounds(counts, size)?;
        let checksum = c.bytes()?;
        if size + HEADER != bytes.len() as u64
            || digest(&bytes[usize::try_from(HEADER)?..]) != checksum
        {
            return Err(Error::Integrity);
        }
        let label = string(&mut c)?;
        let mut tables = Tables::default();
        tables.records(&mut c, counts)?;
        tables.terms(&mut c, counts[3])?;
        if c.at != bytes.len() as u64 || tables.avg() != average {
            return Err(Error::Integrity);
        }
        let header = RouterIndexHeader {
            id: IndexId::generate(&SystemIds),
            corpus_label: label,
            chunk_count: counts[0],
            note_count: counts[1],
            region_count: counts[2],
            term_count: counts[3],
            index_blake3: checksum,
            chunk_blake3: tables.chunks.iter().map(|c| c.digest).collect(),
        };
        assert_eq!(header.chunk_blake3.len(), counts[0] as usize);
        assert!(average > 0.);
        Ok(Self {
            header,
            tables,
            average,
        })
    }
}
