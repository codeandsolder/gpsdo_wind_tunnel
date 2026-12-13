//! Seed-independent nominal satellite propagation, shared in bounded blocks
//! by simultaneous study simulations. Stochastic tracking stays local.
use crate::config::{Scenario, ValidatedScenario};
use crate::ephemeris::TrackSampler;
use crate::numeric::count_f64;
use crate::orbit::{self, Vec3, add};
use crate::rx::ReceiverEpoch;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

const BLOCK_EPOCHS: u64 = 64;

#[derive(Clone, Copy)]
pub struct NominalState {
    pub predicted: Vec3,
    pub truth: Vec3,
    pub clock_residual: f64,
}

struct Propagator<'a> {
    recorded: Vec<TrackSampler<'a>>,
    constellation: orbit::Constellation,
    site: Vec3,
    assumed_site: Vec3,
    survey_offset: bool,
    recorded_offset_s: f64,
    nav_latency_s: f64,
    count: usize,
}

impl<'a> Propagator<'a> {
    fn new(validated: ValidatedScenario<'a>) -> Self {
        let cfg = validated.get();
        let (site, _) = orbit::site_ecef(&cfg.site);
        Self {
            recorded: cfg
                .sky
                .recorded
                .tracks
                .iter()
                .map(crate::ephemeris::Track::sampler)
                .collect(),
            constellation: orbit::Constellation::from_validated(validated),
            site,
            assumed_site: add(site, cfg.site.survey_error_m),
            survey_offset: cfg.site.survey_error_m.iter().any(|&v| v != 0.0),
            recorded_offset_s: cfg.sky.recorded.start_offset_s,
            nav_latency_s: cfg.rx.nav_decode_latency_s,
            count: satellite_count(cfg),
        }
    }

    fn append(
        &mut self,
        time_s: f64,
        output: &mut Vec<Option<NominalState>>,
    ) -> Result<(), String> {
        for index in 0..self.count {
            output.push(
                self.satellite_positions(index, time_s)
                    .map_err(|e| format!("channel {index}: {e}"))?,
            );
        }
        Ok(())
    }

    fn satellite_positions(
        &mut self,
        index: usize,
        time_s: f64,
    ) -> Result<Option<NominalState>, String> {
        if let Some(track) = self.recorded.get_mut(index) {
            let epoch = time_s + self.recorded_offset_s;
            let Some(truth) =
                crate::ephemeris::receive(epoch, self.site, |t| track.truth.state(t))?
            else {
                return Ok(None);
            };
            let predicted = if track.uses_truth() && !self.survey_offset {
                truth
            } else {
                let Some(predicted) = crate::ephemeris::receive(epoch, self.assumed_site, |t| {
                    track.model_state(t, epoch - self.nav_latency_s)
                })?
                else {
                    return Ok(None);
                };
                predicted
            };
            Ok(Some(NominalState {
                predicted: predicted.position_m,
                truth: truth.position_m,
                clock_residual: truth.clock_s - predicted.clock_s,
            }))
        } else {
            let id = u32::try_from(index).map_err(|_| "invalid synthetic satellite index")?;
            let nominal = self
                .constellation
                .received_position(id, time_s, self.site)
                .ok_or("invalid synthetic satellite position")?;
            let predicted = if self.survey_offset {
                self.constellation
                    .received_position(id, time_s, self.assumed_site)
                    .ok_or("invalid synthetic satellite model position")?
            } else {
                nominal
            };
            Ok(Some(NominalState {
                predicted,
                truth: nominal,
                clock_residual: 0.0,
            }))
        }
    }
}

pub fn satellite_count(cfg: &Scenario) -> usize {
    if cfg.sky.recorded.tracks.is_empty() {
        (cfg.sky.planes * cfg.sky.satellites_per_plane) as usize
    } else {
        cfg.sky.recorded.tracks.len()
    }
}

// Compare exactly the inputs to nominal propagation. Recorded tracks
// are immutable Arc-owned arrays, so identity is a sufficient (not
// necessary) witness of equality without scanning a full-day product.
pub fn compatible(a: &Scenario, b: &Scenario) -> bool {
    if !matches!(a.rx.source, crate::replay::ReferenceSource::Model)
        || !matches!(b.rx.source, crate::replay::ReferenceSource::Model)
        || a.receiver_period_steps != b.receiver_period_steps
        || !same([a.step_s, a.duration_s], [b.step_s, b.duration_s])
        || !same(site_key(a), site_key(b))
    {
        return false;
    }
    let (a_sky, b_sky) = (&a.sky, &b.sky);
    if a_sky.recorded.tracks.is_empty() && b_sky.recorded.tracks.is_empty() {
        a_sky.planes == b_sky.planes
            && a_sky.satellites_per_plane == b_sky.satellites_per_plane
            && same(
                [
                    a_sky.orbit_radius_m,
                    a_sky.inclination_deg,
                    a_sky.orbit_phase_deg,
                    a_sky.eccentricity,
                ],
                [
                    b_sky.orbit_radius_m,
                    b_sky.inclination_deg,
                    b_sky.orbit_phase_deg,
                    b_sky.eccentricity,
                ],
            )
    } else {
        Arc::ptr_eq(&a_sky.recorded.tracks, &b_sky.recorded.tracks)
            && same(
                [a_sky.recorded.start_offset_s, a.rx.nav_decode_latency_s],
                [b_sky.recorded.start_offset_s, b.rx.nav_decode_latency_s],
            )
    }
}

const fn site_key(cfg: &Scenario) -> [f64; 6] {
    let site = &cfg.site;
    [
        site.latitude_deg,
        site.longitude_deg,
        site.altitude_m,
        site.survey_error_m[0],
        site.survey_error_m[1],
        site.survey_error_m[2],
    ]
}

fn same<const N: usize>(a: [f64; N], b: [f64; N]) -> bool {
    a.map(f64::to_bits) == b.map(f64::to_bits)
}

struct Block {
    first: u64,
    count: usize,
    frames: Vec<Option<NominalState>>,
}

impl Block {
    fn at(&self, index: u64) -> Option<&[Option<NominalState>]> {
        let offset = usize::try_from(index.checked_sub(self.first)?)
            .ok()?
            .checked_mul(self.count)?;
        self.frames.get(offset..offset.checked_add(self.count)?)
    }
}

// A block has a single rotating owner. Consumers clone the immutable
// block once and process it independently. The next block can be
// published only after every participant has acquired the current one.
struct ExchangeState {
    generation: u64,
    remaining: usize,
    block: Option<Arc<Block>>,
    cancelled: bool,
}

struct Exchange {
    state: Mutex<ExchangeState>,
    ready: Condvar,
    members: u64,
}

impl Exchange {
    fn lock(&self) -> Result<MutexGuard<'_, ExchangeState>, String> {
        self.state
            .lock()
            .map_err(|_| "shared propagation exchange poisoned".into())
    }
}

pub struct Shared {
    exchange: Arc<Exchange>,
    member: u64,
    complete: bool,
}

impl Shared {
    fn acquire(
        &mut self,
        generation: u64,
        final_block: bool,
        build: impl FnOnce() -> Result<Block, String>,
    ) -> Result<Arc<Block>, String> {
        let exchange = &self.exchange;
        let mut state = exchange.lock()?;
        let mut build = Some(build);
        loop {
            if state.cancelled {
                return Err("shared propagation cancelled".into());
            }
            if generation < state.generation || generation > state.generation + 1 {
                return Err("invalid shared propagation generation".into());
            }
            if state.generation == generation {
                if let Some(block) = &state.block {
                    let block = Arc::clone(block);
                    state.remaining -= 1;
                    if state.remaining == 0 {
                        state.block = None;
                        state.generation += 1;
                        exchange.ready.notify_all();
                    }
                    self.complete = final_block;
                    return Ok(block);
                }
                if generation % exchange.members == self.member {
                    // This is the unique owner for this generation.
                    // Expensive propagation happens outside the mutex.
                    drop(state);
                    let build = build.take().ok_or("duplicate propagation block build")?;
                    let block = Arc::new(build()?);
                    state = exchange.lock()?;
                    if state.cancelled {
                        return Err("shared propagation cancelled".into());
                    }
                    state.block = Some(block);
                    state.remaining = usize::try_from(exchange.members)
                        .map_err(|_| "invalid sharing group size")?;
                    exchange.ready.notify_all();
                    continue;
                }
            }
            state = exchange
                .ready
                .wait(state)
                .map_err(|_| "shared propagation exchange poisoned")?;
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if !self.complete {
            // Cancellation also wakes peers if a worker panics or fails
            // during component initialization, before its first block.
            let mut state = self
                .exchange
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.cancelled = true;
            drop(state);
            self.exchange.ready.notify_all();
        }
    }
}

pub fn group(count: usize) -> Result<Vec<Option<Shared>>, String> {
    if count <= 1 {
        return Ok((0..count).map(|_| None).collect());
    }
    let members = u64::try_from(count).map_err(|_| "invalid sharing group size")?;
    let exchange = Arc::new(Exchange {
        state: Mutex::new(ExchangeState {
            generation: 0,
            remaining: 0,
            block: None,
            cancelled: false,
        }),
        ready: Condvar::new(),
        members,
    });
    Ok((0..members)
        .map(|member| {
            Some(Shared {
                exchange: Arc::clone(&exchange),
                member,
                complete: false,
            })
        })
        .collect())
}

enum Mode {
    Local(Vec<Option<NominalState>>),
    Shared {
        member: Shared,
        block: Option<Arc<Block>>,
    },
}

pub struct Frames<'a> {
    mode: Mode,
    propagator: Propagator<'a>,
    period_steps: u64,
    step_s: f64,
    epochs: u64,
}

impl<'a> Frames<'a> {
    pub fn new(validated: ValidatedScenario<'a>, shared: Option<Shared>) -> Result<Self, String> {
        let cfg = validated.get();
        let count = satellite_count(cfg);
        let period_steps = u64::from(cfg.receiver_period_steps);
        let mode = shared.map_or_else(
            || Mode::Local(Vec::with_capacity(count)),
            |member| Mode::Shared {
                member,
                block: None,
            },
        );
        Ok(Self {
            mode,
            propagator: Propagator::new(validated),
            period_steps,
            step_s: cfg.step_s,
            epochs: crate::sim::step_count(validated)? / period_steps,
        })
    }

    pub fn at(&mut self, epoch: ReceiverEpoch) -> Result<&[Option<NominalState>], String> {
        match &mut self.mode {
            Mode::Local(frame) => {
                frame.clear();
                self.propagator.append(epoch.time_s, frame)?;
                Ok(frame)
            }
            Mode::Shared { member, block } => {
                let index = epoch.sample / self.period_steps;
                if index == 0
                    || index > self.epochs
                    || !epoch.sample.is_multiple_of(self.period_steps)
                    || epoch.time_s.to_bits() != (count_f64(epoch.sample) * self.step_s).to_bits()
                {
                    return Err("shared propagation requires the simulation time grid".into());
                }
                if block.as_ref().and_then(|b| b.at(index)).is_none() {
                    let generation =
                        index.checked_sub(1).ok_or("invalid shared epoch")? / BLOCK_EPOCHS;
                    let first = generation * BLOCK_EPOCHS + 1;
                    let end = first.saturating_add(BLOCK_EPOCHS).min(self.epochs + 1);
                    let count = self.propagator.count;
                    let next = member.acquire(generation, end > self.epochs, || {
                        let capacity = usize::try_from(end.saturating_sub(first))
                            .map_err(|_| "propagation block length")?
                            * count;
                        let mut frames = Vec::with_capacity(capacity);
                        for i in first..end {
                            let time = count_f64(i * self.period_steps) * self.step_s;
                            self.propagator.append(time, &mut frames)?;
                        }
                        Ok(Block {
                            first,
                            count,
                            frames,
                        })
                    })?;
                    *block = Some(next);
                }
                block
                    .as_ref()
                    .and_then(|b| b.at(index))
                    .ok_or_else(|| "missing shared propagation epoch".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Block, group};

    #[test]
    fn rotating_exchange_computes_each_block_once_and_releases_cancelled_peers()
    -> Result<(), String> {
        let peers = group(3)?;
        let counts = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(peers.len());
            for peer in peers {
                handles.push(scope.spawn(move || {
                    let mut peer = peer.ok_or("missing shared participant")?;
                    let mut built = 0;
                    for generation in 0..10 {
                        let block = peer.acquire(generation, generation == 9, || {
                            built += 1;
                            Ok(Block {
                                first: generation,
                                count: 1,
                                frames: vec![None],
                            })
                        })?;
                        assert_eq!(block.first, generation);
                        assert_eq!(block.at(generation).map(<[_]>::len), Some(1));
                    }
                    Ok::<_, String>(built)
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().map_err(|_| "worker panic".to_owned())?)
                .collect::<Result<Vec<_>, _>>()
        })?;
        assert_eq!(counts, [4, 3, 3]);

        let mut peers = group(2)?;
        let mut first = peers.remove(0).ok_or("missing participant")?;
        drop(peers);
        assert!(
            first
                .acquire(0, false, || Err("unexpected build".into()))
                .is_err()
        );
        Ok(())
    }
    #[test]
    fn propagation_failure_after_first_block_cancels_waiting_simulations() -> Result<(), String> {
        let peers = group(2)?;
        let results = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for peer in peers {
                handles.push(scope.spawn(move || {
                    let mut peer = peer.ok_or("missing participant")?;
                    peer.acquire(0, false, || {
                        Ok(Block {
                            first: 0,
                            count: 1,
                            frames: vec![None],
                        })
                    })?;
                    // The second owner fails during computation. The
                    // other member must be released even if already waiting.
                    peer.acquire(1, true, || Err("invalid orbit product".into()))?;
                    Ok::<_, String>(())
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().map_err(|_| "worker panic".to_owned()))
                .collect::<Result<Vec<_>, _>>()
        })?;
        assert_eq!(
            results,
            [
                Err("shared propagation cancelled".into()),
                Err("invalid orbit product".into())
            ]
        );
        Ok(())
    }
}
