//! Toplu sözcük çözücü arayüzü ve CPU başvuru uygulaması.
//!
//! Çekirdek CUDA'yı bilmez: GPU havuzu (`kokten2-gpu`) bu özelliği uygular.
//! Bütün uygulamalar kanonik CPU aramasıyla **birebir** aynı sonucu vermelidir:
//! `solve_best` için [`crate::search::best`], `solve_topk` için [`crate::search::topk`].

use crate::alphabet::fold;
use crate::analyzer::{bounds_from_raw, Analyzer};
use crate::encoder::Tokenizer;
use crate::error::KoktenError;
use crate::search::{self, Raw, TopK};
use rayon::prelude::*;
use serde::Serialize;
use smallvec::SmallVec;
use std::time::Instant;

/// Çözücü raporu.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SolveReport {
    pub solver: String,
    pub words: usize,
    /// Çözücüde (ör. GPU'da) bulunan çözüm sayısı.
    pub solved: usize,
    /// Çözücüye gönderilemeyen ya da geri dönen sözcükler (CPU'da çözüldü).
    pub cpu_fallback: usize,
    pub seconds: f64,
    /// Adım süreleri: benzersiz sözcük toplama, çözücü, önbellek doldurma.
    pub collect_s: f64,
    pub solve_s: f64,
    pub fill_s: f64,
    /// Aygıt başına ayrıntı (GPU havuzu doldurur).
    pub devices: Vec<serde_json::Value>,
    pub notes: Vec<String>,
}

/// Toplu en iyi çözüm / top-k çözücüsü.
pub trait BatchSolver: Sync {
    fn name(&self) -> String;

    /// Alfabe kodlu sözcükler + büyük harf bayrakları → en iyi ham çözüm.
    fn solve_best(&self, words: &[&[u8]], caps: &[u8], report: &mut SolveReport) -> Result<Vec<Option<Raw>>, KoktenError>;

    /// Top-k (v1 `all` anlamı). Varsayılan: CPU başvuru yolu.
    fn solve_topk(&self, words: &[&[u8]], caps: &[u8], margin: i32, max: usize, report: &mut SolveReport) -> Result<Vec<TopK>, KoktenError> {
        let t = &Analyzer::global().tables;
        report.cpu_fallback += words.len();
        Ok(words.par_iter().zip(caps.par_iter()).map(|(w, &c)| search::topk(t, w, c, margin, max)).collect())
    }
}

/// CPU başvuru çözücüsü (rayon).
pub struct CpuSolver;

impl BatchSolver for CpuSolver {
    fn name(&self) -> String {
        format!("cpu×{}", rayon::current_num_threads())
    }
    fn solve_best(&self, words: &[&[u8]], caps: &[u8], report: &mut SolveReport) -> Result<Vec<Option<Raw>>, KoktenError> {
        let t = &Analyzer::global().tables;
        let r: Vec<Option<Raw>> = words.par_iter().zip(caps.par_iter()).map(|(w, &c)| search::best(t, w, c)).collect();
        report.solved += r.iter().filter(|x| x.is_some()).count();
        Ok(r)
    }
    fn solve_topk(&self, words: &[&[u8]], caps: &[u8], margin: i32, max: usize, report: &mut SolveReport) -> Result<Vec<TopK>, KoktenError> {
        let t = &Analyzer::global().tables;
        report.solved += words.len();
        Ok(words.par_iter().zip(caps.par_iter()).map(|(w, &c)| search::topk(t, w, c, margin, max)).collect())
    }
}

impl Tokenizer {
    /// Metinlerdeki önbellekte olmayan benzersiz sözcükleri çözücüyle çözüp sözcük
    /// sınırı önbelleğini doldurur. Ardından gelen kodlama yalnız önbellekten okur.
    pub fn prefill(&self, texts: &[&str], solver: &dyn BatchSolver) -> Result<SolveReport, KoktenError> {
        let t0 = Instant::now();
        let mut rep = SolveReport { solver: solver.name(), ..Default::default() };
        let words = self.collect_unknown_words(texts);
        rep.collect_s = t0.elapsed().as_secs_f64();
        rep.words = words.len();
        if words.is_empty() {
            rep.seconds = t0.elapsed().as_secs_f64();
            return Ok(rep);
        }
        let folded: Vec<Option<crate::alphabet::Folded>> = words.par_iter().map(|w| fold(w)).collect();
        let mut idx = Vec::with_capacity(words.len());
        let mut codes: Vec<&[u8]> = Vec::with_capacity(words.len());
        let mut caps = Vec::with_capacity(words.len());
        for (i, f) in folded.iter().enumerate() {
            if let Some(f) = f {
                if f.len() <= search::MAX_WORD_CODES {
                    idx.push(i);
                    codes.push(&f.codes[..]);
                    caps.push(Analyzer::caps_of(f));
                }
            }
        }
        let t1 = Instant::now();
        let res = solver.solve_best(&codes, &caps, &mut rep)?;
        rep.solve_s = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let mut slot: Vec<Option<Raw>> = vec![None; words.len()];
        for (k, r) in idx.into_iter().zip(res) {
            slot[k] = r;
        }
        let an = self.analyzer;
        let bounds: Vec<(&str, SmallVec<[u32; 8]>)> = (0..words.len())
            .into_par_iter()
            .map(|i| {
                let mut b = SmallVec::new();
                match (&folded[i], &slot[i]) {
                    (Some(f), Some(r)) => bounds_from_raw(f, r, words[i].len(), &mut b),
                    _ => an.word_bounds(words[i], &mut b),
                }
                (words[i], b)
            })
            .collect();
        rep.cpu_fallback += slot.iter().filter(|s| s.is_none()).count();
        self.insert_word_bounds(&bounds);
        rep.fill_s = t2.elapsed().as_secs_f64();
        rep.seconds = t0.elapsed().as_secs_f64();
        Ok(rep)
    }
}
