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
    let add = u64::try_from(s.len())?
        .checked_add(4)
        .ok_or(Error::Overflow)?;
    if u64::try_from(v.len())?
        .checked_add(add)
        .ok_or(Error::Overflow)?
        > IRX_BYTES_MAX
    {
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
fn add_str_len(acc: &mut u64, s: &str) -> Result<()> {
    valid(s)?;
    let bytes = u64::try_from(s.len())?
        .checked_add(4)
        .ok_or(Error::Overflow)?;
    *acc = acc.checked_add(bytes).ok_or(Error::Limit)?;
    if *acc > IRX_BYTES_MAX - HEADER {
        return Err(Error::Limit);
    }
    assert!(*acc >= bytes);
    assert!(*acc <= IRX_BYTES_MAX - HEADER);
    Ok(())
}
impl Tables {
    fn validate_records(&self, counts: [u32; 4]) -> Result<u64> {
        let [chunks, notes, regions, _] = counts;
        let mut bytes = 0u64;
        let mut labels = HashSet::with_capacity(self.chunks.len());
        let mut files = HashSet::with_capacity(self.chunks.len());
        for c in &self.chunks {
            add_str_len(&mut bytes, &c.label)?;
            add_str_len(&mut bytes, &c.file)?;
            bytes = bytes.checked_add(32).ok_or(Error::Limit)?;
            if !c.file.ends_with(".ikv") || c.file.contains(['/', '\\']) || c.digest == [0; 32] {
                return Err(Error::Provenance);
            }
            if !labels.insert(c.label.as_str()) || !files.insert(c.file.as_str()) {
                return Err(Error::Duplicate);
            }
        }
        for n in &self.notes {
            add_str_len(&mut bytes, &n.filename)?;
            bytes = bytes.checked_add(4).ok_or(Error::Limit)?;
            if n.chunk >= chunks {
                return Err(Error::Geometry);
            }
        }
        for r in &self.regions {
            if r.note >= notes
                || r.len == 0
                || r.len > ROUTER_PASSAGE_CHARS_MAX
                || r.hub_target.is_some_and(|h| h >= notes)
            {
                return Err(Error::Geometry);
            }
        }
        bytes = bytes
            .checked_add(12 * u64::from(regions))
            .ok_or(Error::Limit)?;
        if bytes > IRX_BYTES_MAX - HEADER {
            return Err(Error::Limit);
        }
        assert_eq!(labels.len(), self.chunks.len());
        assert_eq!(files.len(), self.chunks.len());
        Ok(bytes)
    }
    fn validate_postings(&self) -> Result<u64> {
        let mut bytes = 0u64;
        let mut total = 0usize;
        for (term, list) in &self.postings {
            add_str_len(&mut bytes, term)?;
            let n = list.len();
            total = total.checked_add(n).ok_or(Error::Limit)?;
            if n == 0 || total > TOTAL_POSTINGS_MAX || n > self.regions.len() {
                return Err(Error::Limit);
            }
            let list_bytes = u64::try_from(n)?
                .checked_mul(6)
                .and_then(|v| v.checked_add(4))
                .ok_or(Error::Limit)?;
            bytes = bytes.checked_add(list_bytes).ok_or(Error::Limit)?;
            if bytes > IRX_BYTES_MAX - HEADER {
                return Err(Error::Limit);
            }
            let mut prev: Option<u32> = None;
            for &(id, tf) in list {
                if id as usize >= self.regions.len() || tf == 0 || prev.is_some_and(|j| j >= id) {
                    return Err(Error::Geometry);
                }
                prev = Some(id);
            }
        }
        assert!(total >= self.postings.len());
        assert!(total <= TOTAL_POSTINGS_MAX);
        Ok(bytes)
    }
    fn write_header(&self, header: &mut [u8], counts: [u32; 4], payload: u64, checksum: [u8; 32]) {
        assert_eq!(header.len() as u64, HEADER);
        header[..8].copy_from_slice(MAGIC);
        let words = [
            IRX_VERSION_REQUIRED,
            counts[0],
            counts[1],
            counts[2],
            counts[3],
            0,
            0,
            self.avg().to_bits(),
            0,
        ];
        for (i, word) in words.into_iter().enumerate() {
            let at = 8 + i * 4;
            header[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        header[44..52].copy_from_slice(&payload.to_le_bytes());
        header[52..84].copy_from_slice(&checksum);
        assert_eq!(&header[..8], MAGIC);
    }
    pub fn encode(&self, label: &str) -> Result<Vec<u8>> {
        let counts = [
            check_count(self.chunks.len(), CHUNKS_MAX)?,
            check_count(self.notes.len(), ITEMS_MAX)?,
            check_count(self.regions.len(), ITEMS_MAX)?,
            check_count(self.postings.len(), ITEMS_MAX)?,
        ];
        let mut payload_bytes = 0u64;
        add_str_len(&mut payload_bytes, label)?;
        let records_bytes = self.validate_records(counts)?;
        let postings_bytes = self.validate_postings()?;
        payload_bytes = payload_bytes
            .checked_add(records_bytes)
            .and_then(|v| v.checked_add(postings_bytes))
            .ok_or(Error::Limit)?;
        count_bounds(counts, payload_bytes)?;
        let header_len = usize::try_from(HEADER)?;
        let total_len = usize::try_from(HEADER + payload_bytes)?;
        let mut out = Vec::with_capacity(total_len);
        out.resize(header_len, 0);
        put(&mut out, label)?;
        for c in &self.chunks {
            put(&mut out, &c.label)?;
            put(&mut out, &c.file)?;
            out.extend_from_slice(&c.digest);
        }
        for n in &self.notes {
            put(&mut out, &n.filename)?;
            out.extend_from_slice(&n.chunk.to_le_bytes());
        }
        for r in &self.regions {
            for v in [r.note, r.len, r.hub_target.unwrap_or(u32::MAX)] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for (term, list) in &self.postings {
            put(&mut out, term)?;
            out.extend_from_slice(&u32::try_from(list.len())?.to_le_bytes());
            for &(id, tf) in list {
                out.extend_from_slice(&id.to_le_bytes());
                out.extend_from_slice(&tf.to_le_bytes());
            }
        }
        assert_eq!(out.len(), total_len);
        let checksum = digest(&out[header_len..]);
        self.write_header(&mut out[..header_len], counts, payload_bytes, checksum);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_tables() -> Tables {
        Tables {
            chunks: vec![
                Chunk {
                    label: "c0".into(),
                    file: "c0.ikv".into(),
                    digest: [1; 32],
                },
                Chunk {
                    label: "c1".into(),
                    file: "c1.ikv".into(),
                    digest: [2; 32],
                },
            ],
            notes: vec![
                Note {
                    filename: "a.md".into(),
                    chunk: 0,
                },
                Note {
                    filename: "b.md".into(),
                    chunk: 1,
                },
            ],
            regions: vec![
                Region {
                    note: 0,
                    len: 120,
                    hub_target: Some(1),
                },
                Region {
                    note: 1,
                    len: 80,
                    hub_target: None,
                },
            ],
            postings: BTreeMap::from([
                ("alpha".into(), vec![(0, 2), (1, 1)]),
                ("beta".into(), vec![(1, 3)]),
            ]),
        }
    }

    #[test]
    fn encode_round_trips_identically_through_load() {
        let tables = valid_tables();
        let bytes = tables.encode("corpus").unwrap();
        let loaded = RouterIndex::load(&bytes).unwrap();
        assert_eq!(loaded.header.corpus_label, "corpus");
        assert_eq!(loaded.header.chunk_count, 2);
        assert_eq!(loaded.header.note_count, 2);
        assert_eq!(loaded.header.region_count, 2);
        assert_eq!(loaded.header.term_count, 2);
        assert_eq!(loaded.average, 100.0);
        assert_eq!(loaded.tables.encode("corpus").unwrap(), bytes);
    }

    #[test]
    fn encode_rejects_every_invalid_table_before_load() {
        // Bad label
        assert_eq!(valid_tables().encode(" ").err(), Some(Error::Encoding));
        // Bad chunk file / zero digest / duplicate label & file
        let mut t = valid_tables();
        t.chunks[0].file = "sub/c0.ikv".into();
        assert_eq!(t.encode("ok").err(), Some(Error::Provenance));
        let mut t = valid_tables();
        t.chunks[0].file = "c0.bin".into();
        assert_eq!(t.encode("ok").err(), Some(Error::Provenance));
        let mut t = valid_tables();
        t.chunks[0].digest = [0; 32];
        assert_eq!(t.encode("ok").err(), Some(Error::Provenance));
        let mut t = valid_tables();
        t.chunks[1].label = "c0".into();
        assert_eq!(t.encode("ok").err(), Some(Error::Duplicate));
        let mut t = valid_tables();
        t.chunks[1].file = "c0.ikv".into();
        assert_eq!(t.encode("ok").err(), Some(Error::Duplicate));
        // Note out of chunk range
        let mut t = valid_tables();
        t.notes[0].chunk = 2;
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        // Region note/len/hub bounds
        let mut t = valid_tables();
        t.regions[0].note = 2;
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        let mut t = valid_tables();
        t.regions[0].len = 0;
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        let mut t = valid_tables();
        t.regions[0].len = ROUTER_PASSAGE_CHARS_MAX + 1;
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        let mut t = valid_tables();
        t.regions[0].hub_target = Some(2);
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        // Postings empty / unsorted / duplicate / zero tf / out-of-range region
        let mut t = valid_tables();
        t.postings.insert("empty".into(), vec![]);
        assert_eq!(t.encode("ok").err(), Some(Error::Limit));
        let mut t = valid_tables();
        t.postings.insert("unsorted".into(), vec![(1, 1), (0, 1)]);
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        let mut t = valid_tables();
        t.postings.insert("dup".into(), vec![(0, 1), (0, 2)]);
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        let mut t = valid_tables();
        t.postings.insert("zerotf".into(), vec![(0, 0)]);
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
        let mut t = valid_tables();
        t.postings.insert("oob".into(), vec![(2, 1)]);
        assert_eq!(t.encode("ok").err(), Some(Error::Geometry));
    }
}
