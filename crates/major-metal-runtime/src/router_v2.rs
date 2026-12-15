//! Full-body, bounded lexical routing. The hot path only visits query postings.
use crate::{Error, Result};
use major_metal_core::{Milliseconds, limits::*};
use major_metal_format::irx::*;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    time::Instant,
};
const SUFFIXES_MAX: usize = 16;
const ROUTER_QUERY_BYTES_MAX: usize = 65536;
const ROUTER_SUBTERMS_MAX: usize = 4 * ROUTER_QUERY_TERMS_MAX as usize;
const STOP: &[&str] = &[
    "a", "the", "an", "in", "of", "on", "to", "by", "at", "as", "is", "it", "or", "and", "do",
    "for", "how", "what", "are", "that", "with", "from", "into", "this", "which", "does", "can",
];
fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
}
fn terms(query: &str) -> Result<Vec<(&str, String)>> {
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for word in words(query) {
        let whole = word.to_lowercase();
        if STOP.contains(&whole.as_str()) || !seen.insert(whole.clone()) {
            continue;
        }
        if seen.len() > ROUTER_QUERY_TERMS_MAX as usize || whole.len() > STRING_BYTES_MAX {
            return Err(Error::Limit);
        }
        terms.push((word, whole));
    }
    assert_eq!(terms.len(), seen.len());
    assert!(terms.len() <= u128::BITS as usize);
    Ok(terms)
}
fn split(word: &str, max: usize) -> Vec<String> {
    if max == 0 || word.is_empty() {
        return Vec::new();
    }
    let chars: Vec<_> = word.char_indices().collect();
    let mut start = 0;
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for i in 1..chars.len() {
        let prev = chars[i - 1].1;
        let (at, c) = chars[i];
        let acronym =
            prev.is_uppercase() && chars.get(i + 1).is_some_and(|(_, n)| n.is_lowercase());
        if (c.is_uppercase() && (prev.is_lowercase() || acronym))
            || prev.is_numeric() != c.is_numeric()
        {
            let part = word[start..at].to_lowercase();
            if seen.insert(part.clone()) {
                out.push(part);
                if out.len() == max {
                    assert!(out.len() <= max);
                    return out;
                }
            }
            start = at;
        }
    }
    let tail = word[start..].to_lowercase();
    if seen.insert(tail.clone()) {
        out.push(tail);
    }
    assert!(!out.is_empty());
    assert!(out.len() <= max);
    assert!(out.len() <= word.len());
    out
}
fn hub(line: &str, names: &HashMap<String, u32>) -> Option<u32> {
    let (_, tail) = line.split_once("](")?;
    if tail.contains("](") {
        return None;
    }
    let dest = tail
        .split_once(')')?
        .0
        .split('#')
        .next()?
        .rsplit('/')
        .next()?;
    names.get(&dest.to_lowercase()).copied()
}
pub struct IndexBuilder {
    tables: Tables,
    filenames: HashMap<String, u32>,
    added: HashSet<u32>,
    total: usize,
    term_bytes: u64,
}
impl IndexBuilder {
    /// Register all filenames before adding bodies so hub links are order-independent.
    pub fn new(chunks: Vec<Chunk>, notes: Vec<Note>) -> Result<Self> {
        if chunks.is_empty()
            || chunks.len() > CHUNKS_MAX
            || notes.is_empty()
            || notes.len() > ITEMS_MAX
        {
            return Err(Error::Limit);
        }
        let mut filenames = HashMap::new();
        for (i, n) in notes.iter().enumerate() {
            if n.chunk as usize >= chunks.len()
                || n.filename.len() > STRING_BYTES_MAX
                || filenames
                    .insert(n.filename.to_lowercase(), u32::try_from(i)?)
                    .is_some()
            {
                return Err(Error::InvalidConfig);
            }
        }
        assert_eq!(notes.len(), filenames.len());
        assert!(!chunks.is_empty());
        Ok(Self {
            tables: Tables {
                chunks,
                notes,
                ..Default::default()
            },
            filenames,
            added: HashSet::new(),
            total: 0,
            term_bytes: 0,
        })
    }
    pub fn add(&mut self, note: u32, text: &str) -> Result<()> {
        if text.len() as u64 > CLI_PROMPT_FILE_BYTES_MAX {
            return Err(Error::Limit);
        }
        let name = self
            .tables
            .notes
            .get(note as usize)
            .ok_or(Error::InvalidConfig)?
            .filename
            .clone();
        if self.added.contains(&note) {
            return Err(Error::Limit);
        }
        self.region(note, &name, None)?;
        let mut passage = String::new();
        let mut size = 0;
        for line in text.lines() {
            let target = if line.contains("](") {
                hub(line, &self.filenames)
            } else {
                None
            };
            if target.is_some() && size > 0 {
                self.region(note, &passage, None)?;
                passage.clear();
                size = 0;
            }
            for c in line.chars().chain([' ']) {
                if size == ROUTER_PASSAGE_CHARS_MAX {
                    self.region(note, &passage, target)?;
                    passage.clear();
                    size = 0;
                }
                passage.push(c);
                size += 1;
            }
            if target.is_some() {
                self.region(note, &passage, target)?;
                passage.clear();
                size = 0;
            }
        }
        if size > 0 {
            self.region(note, &passage, None)?
        }
        let inserted = self.added.insert(note);
        assert!(inserted);
        assert!(size <= ROUTER_PASSAGE_CHARS_MAX);
        assert!(self.added.len() <= self.tables.notes.len());
        Ok(())
    }
    fn region(&mut self, note: u32, body: &str, target: Option<u32>) -> Result<()> {
        let mut tf = BTreeMap::new();
        let mut len = 0;
        for word in words(body) {
            len += 1;
            if word.len() > STRING_BYTES_MAX {
                return Err(Error::Limit);
            }
            let whole = word.to_lowercase();
            let mut forms = split(word, STRING_BYTES_MAX);
            if !forms.contains(&whole) {
                forms.push(whole);
            }
            for term in forms {
                if !STOP.contains(&term.as_str()) {
                    *tf.entry(term).or_insert(0u16) += 1
                }
            }
        }
        if tf.is_empty() {
            return Ok(());
        }
        let table = &mut self.tables;
        let next_total = self.total.checked_add(tf.len()).ok_or(Error::Limit)?;
        if next_total > TOTAL_POSTINGS_MAX || table.regions.len() >= ITEMS_MAX {
            return Err(Error::Limit);
        }
        let mut new_terms = 0usize;
        let mut next_term_bytes = self.term_bytes;
        for term in tf.keys() {
            if !table.postings.contains_key(term) {
                // Reject oversized dictionaries before mutating postings or counters.
                let bytes = term.len() as u64;
                next_term_bytes = next_term_bytes.checked_add(bytes).ok_or(Error::Limit)?;
                if next_term_bytes > IRX_BYTES_MAX || bytes > STRING_BYTES_MAX as u64 {
                    return Err(Error::Limit);
                }
                new_terms += 1;
            }
        }
        if table.postings.len().saturating_add(new_terms) > ITEMS_MAX {
            return Err(Error::Limit);
        }
        let id = u32::try_from(table.regions.len())?;
        self.total = next_total;
        self.term_bytes = next_term_bytes;
        for (term, n) in tf {
            table.postings.entry(term).or_default().push((id, n));
        }
        table.regions.push(Region {
            note,
            len,
            hub_target: target,
        });
        assert!(len > 0);
        assert!(len <= ROUTER_PASSAGE_CHARS_MAX);
        Ok(())
    }
    pub fn finish(self, label: &str) -> Result<Vec<u8>> {
        if self.added.len() != self.tables.notes.len() {
            return Err(Error::Missing);
        }
        Ok(self.tables.encode(label)?)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteTier {
    Tier0Filename,
    Tier1Primary,
    Tier2Complementary,
}
#[derive(Debug)]
pub struct RouteDecision {
    pub tier: RouteTier,
    pub selected_chunks: Vec<String>,
    pub effective_query: String,
    pub stripped_suffixes: Vec<String>,
    pub primary_idf_coverage: f64,
    pub routing_ms: Milliseconds,
    pub postings_examined: u32,
}
fn clean(query: &str) -> (String, Vec<String>) {
    let mut end = query.trim_end();
    let mut removed = Vec::new();
    let mut quoted = None;
    let mut breaks = Vec::new();
    let mut escape = false;
    for (pos, c) in end.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if c == '\\' {
            escape = true;
            continue;
        }
        if quoted == Some(c) {
            quoted = None
        } else if quoted.is_none() {
            if matches!(c, '"' | '`')
                || (c == '\'' && (pos == 0 || end[..pos].ends_with(char::is_whitespace)))
            {
                quoted = Some(c)
            } else if matches!(c, '.' | '!' | '?' | '\n') {
                breaks.push(pos + 1)
            }
        }
    }
    for at in breaks.into_iter().rev() {
        if at >= end.len() {
            continue;
        }
        let tail = end[at..].trim();
        if tail.is_empty() {
            continue;
        }
        let lower = tail.to_lowercase();
        if ![
            "cite the ",
            "cite your ",
            "do not modify ",
            "return only ",
            "answer in ",
            "use only the ",
            "explain the execution path",
        ]
        .iter()
        .any(|p| lower.starts_with(p))
        {
            break;
        }
        removed.push(tail.to_string());
        end = end[..at].trim_end();
        if removed.len() >= SUFFIXES_MAX {
            break;
        }
    }
    removed.reverse();
    assert!(removed.len() <= SUFFIXES_MAX);
    assert!(end.len() <= query.len());
    (end.trim().into(), removed)
}
#[derive(Default, Clone, Copy)]
struct Score {
    value: f64,
    mask: u128,
}
pub struct Router {
    index: RouterIndex,
    filenames: HashMap<String, usize>,
}
fn coverage(mut mask: u128, weights: &[f64]) -> f64 {
    let mut score = 0.;
    for _ in 0..mask.count_ones() {
        let bit = mask.trailing_zeros() as usize;
        score += weights[bit];
        mask &= mask - 1;
    }
    assert_eq!(mask, 0);
    assert!(score >= 0.);
    score
}
impl Router {
    pub fn load(data: &[u8]) -> Result<Self> {
        let index = RouterIndex::load(data)?;
        let mut filenames = HashMap::new();
        for n in &index.tables.notes {
            if filenames
                .insert(n.filename.to_lowercase(), n.chunk as usize)
                .is_some()
            {
                return Err(Error::Corrupt);
            }
        }
        assert_eq!(filenames.len(), index.tables.notes.len());
        assert!(index.average > 0.);
        Ok(Self { index, filenames })
    }
    pub fn chunks(&self) -> &[Chunk] {
        &self.index.tables.chunks
    }
    pub fn header(&self) -> &RouterIndexHeader {
        &self.index.header
    }
    fn filename(&self, s: &str, anchor: Option<&str>) -> Option<usize> {
        s.split(|c: char| !c.is_alphanumeric() && !matches!(c, '_' | '-' | '.'))
            .find_map(|w| {
                let &id = self
                    .filenames
                    .get(&w.trim_end_matches('.').to_lowercase())?;
                (Some(self.chunks()[id].label.as_str()) != anchor).then_some(id)
            })
    }
    fn idf(&self, s: &str) -> f64 {
        let table = &self.index.tables;
        table.postings.get(s).map_or(0., |v| {
            ((table.regions.len() as f64 + 1.) / (v.len() as f64 + 0.5)).ln()
        })
    }
    fn scores(
        &self,
        terms: &[(&str, String)],
        d: &mut RouteDecision,
    ) -> Result<(HashMap<u32, Score>, Vec<f64>)> {
        let mut regions = HashMap::<u32, Score>::new();
        let mut weights = Vec::new();
        let mut subterms_remaining = ROUTER_SUBTERMS_MAX;
        for (w, whole) in terms {
            let forms = split(w, subterms_remaining);
            let mut partial = HashMap::new();
            let mut combined = 0.;
            if forms.len() > 1 || (forms.len() == 1 && forms[0] != *whole) {
                subterms_remaining = subterms_remaining.saturating_sub(forms.len());
                for s in &forms {
                    if STOP.contains(&s.as_str()) {
                        continue;
                    }
                    combined += self.accumulate(s, &mut partial, d, false)?;
                }
            }
            let direct = self.accumulate(whole, &mut partial, d, true)?;
            let weight = combined.max(direct);
            if weight == 0. {
                continue;
            }
            let bit = 1u128 << weights.len();
            weights.push(weight);
            for (id, value) in partial {
                let best = regions.entry(id).or_default();
                best.value += value;
                best.mask |= bit;
            }
        }
        assert!(weights.len() <= 128);
        assert!(d.postings_examined <= ROUTER_POSTINGS_MAX);
        Ok((regions, weights))
    }
    fn accumulate(
        &self,
        term: &str,
        partial: &mut HashMap<u32, f64>,
        d: &mut RouteDecision,
        whole: bool,
    ) -> Result<f64> {
        let t = &self.index.tables;
        let Some(list) = t.postings.get(term) else {
            return Ok(0.);
        };
        let n = u32::try_from(list.len())?;
        if n > ROUTER_POSTINGS_MAX - d.postings_examined {
            return Err(Error::Limit);
        }
        d.postings_examined += n;
        let idf = self.idf(term);
        for &(id, tf) in list {
            let len = f64::from(t.regions[id as usize].len) / f64::from(self.index.average);
            let tf = f64::from(tf);
            let points = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len));
            let score = partial.entry(id).or_default();
            if whole {
                *score = score.max(points)
            } else {
                *score += points
            }
        }
        assert!(idf > 0.);
        assert!(d.postings_examined >= n);
        Ok(idf)
    }
    fn rank(
        &self,
        terms: &[(&str, String)],
        d: &mut RouteDecision,
        limit: u32,
        anchor: Option<&str>,
    ) -> Result<()> {
        let t = &self.index.tables;
        let (regions, weights) = self.scores(terms, d)?;
        let mut chunks = vec![Score::default(); t.chunks.len()];
        let total = weights.iter().sum::<f64>().max(f64::EPSILON);
        for (id, s) in regions {
            let r = &t.regions[id as usize];
            let note = r.hub_target.unwrap_or(r.note);
            let c = &mut chunks[t.notes[note as usize].chunk as usize];
            c.value = c
                .value
                .max(s.value * (1. + 1.25 * coverage(s.mask, &weights) / total));
            c.mask |= s.mask;
        }
        let mut used = 0;
        for round in 0..limit {
            let mut best = None;
            let mut high = -1.;
            for (i, c) in chunks.iter().enumerate() {
                let label = &t.chunks[i].label;
                if Some(label.as_str()) == anchor || d.selected_chunks.contains(label) {
                    continue;
                }
                let new = coverage(c.mask & !used, &weights) / total;
                if round > 0 && new * 100. < f64::from(ROUTER_COMPLEMENTARY_IDF_GATE_PCT) {
                    continue;
                }
                let score = if round == 0 { c.value } else { c.value * new };
                if score > high {
                    high = score;
                    best = Some(i)
                }
            }
            let Some(i) = best else { break };
            used |= chunks[i].mask;
            d.selected_chunks.push(t.chunks[i].label.clone());
            if round == 0 {
                d.primary_idf_coverage = (coverage(used, &weights) / total).min(1.)
            } else {
                d.tier = RouteTier::Tier2Complementary
            }
        }
        if d.selected_chunks.is_empty() {
            return Err(Error::Missing);
        }
        assert!(d.selected_chunks.len() <= limit as usize);
        assert!(d.primary_idf_coverage <= 1.);
        Ok(())
    }
    pub fn route(&self, query: &str, limit: u32, anchor: Option<&str>) -> Result<RouteDecision> {
        let start = Instant::now();
        if !(1..=ROUTER_TOP_CHUNKS_MAX).contains(&limit) || query.len() > ROUTER_QUERY_BYTES_MAX {
            return Err(Error::Limit);
        }
        if anchor.is_some_and(|s| !self.chunks().iter().any(|c| c.label == s)) {
            return Err(Error::Missing);
        }
        let (effective_query, stripped_suffixes) = clean(query);
        if effective_query.is_empty() {
            return Err(Error::InvalidConfig);
        }
        let terms = terms(&effective_query)?;
        let mut d = RouteDecision {
            effective_query: String::new(),
            stripped_suffixes,
            tier: RouteTier::Tier1Primary,
            selected_chunks: vec![],
            primary_idf_coverage: 0.,
            routing_ms: Milliseconds(0.),
            postings_examined: 0,
        };
        if let Some(i) = self.filename(&effective_query, anchor) {
            d.tier = RouteTier::Tier0Filename;
            d.selected_chunks.push(self.chunks()[i].label.clone());
            d.primary_idf_coverage = 1.;
        } else {
            self.rank(&terms, &mut d, limit, anchor)?
        }
        d.effective_query = effective_query;
        d.routing_ms = Milliseconds(start.elapsed().as_secs_f64() * 1000.);
        assert!(!d.selected_chunks.is_empty());
        assert!(d.routing_ms.0.is_finite());
        Ok(d)
    }
}
