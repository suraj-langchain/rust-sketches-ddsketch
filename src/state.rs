use std::{error, fmt};

use crate::store::Store;
use crate::{Config, DDSketch};

/// Borrowed configuration needed to restore or merge a [`DDSketch`].
///
/// The derived fields are included so callers can preserve the exact mapping
/// configuration without reconstructing it through floating-point arithmetic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfigState {
    pub max_num_bins: u32,
    pub gamma: f64,
    pub gamma_ln: f64,
    pub min_value: f64,
    pub offset: i32,
}

/// Borrowed state for one positive or negative DDSketch store.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoreStateRef<'a> {
    pub bins: &'a [u64],
    pub count: u64,
    pub min_key: i32,
    pub max_key: i32,
    pub offset: i32,
    pub is_collapsed: bool,
}

/// Borrowed state for a complete [`DDSketch`].
///
/// This representation lets columnar and other structured storage formats
/// merge sketch state without first serializing and deserializing an owned
/// `DDSketch` for every input row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DDSketchStateRef<'a> {
    pub config: ConfigState,
    pub positive_store: Option<StoreStateRef<'a>>,
    pub negative_store: Option<StoreStateRef<'a>>,
    pub zero_count: u64,
    pub min: f64,
    pub max: f64,
    pub sum: f64,
}

/// Error returned when borrowed DDSketch state is invalid or incompatible.
#[derive(Clone, Debug, PartialEq)]
pub enum DDSketchStateError {
    InvalidConfig(&'static str),
    InvalidStore {
        store: &'static str,
        reason: &'static str,
    },
    CountOverflow,
    IncompatibleConfig,
}

impl fmt::Display for DDSketchStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => write!(f, "invalid DDSketch configuration: {reason}"),
            Self::InvalidStore { store, reason } => {
                write!(f, "invalid DDSketch {store} store: {reason}")
            }
            Self::CountOverflow => write!(f, "DDSketch count exceeds u64::MAX"),
            Self::IncompatibleConfig => {
                write!(f, "can not merge sketches with different configs")
            }
        }
    }
}

impl error::Error for DDSketchStateError {}

impl ConfigState {
    fn validate(self) -> Result<(), DDSketchStateError> {
        if self.max_num_bins == 0 {
            return Err(DDSketchStateError::InvalidConfig(
                "max_num_bins must be greater than zero",
            ));
        }
        if !self.gamma.is_finite() || self.gamma <= 1.0 {
            return Err(DDSketchStateError::InvalidConfig(
                "gamma must be finite and greater than one",
            ));
        }
        if !self.gamma_ln.is_finite() || self.gamma_ln <= 0.0 {
            return Err(DDSketchStateError::InvalidConfig(
                "gamma_ln must be finite and greater than zero",
            ));
        }
        if !self.min_value.is_finite() || self.min_value <= 0.0 {
            return Err(DDSketchStateError::InvalidConfig(
                "min_value must be finite and greater than zero",
            ));
        }
        Ok(())
    }

    fn into_config(self) -> Config {
        Config {
            max_num_bins: self.max_num_bins,
            gamma: self.gamma,
            gamma_ln: self.gamma_ln,
            min_value: self.min_value,
            offset: self.offset,
        }
    }
}

impl From<Config> for ConfigState {
    fn from(config: Config) -> Self {
        Self {
            max_num_bins: config.max_num_bins,
            gamma: config.gamma,
            gamma_ln: config.gamma_ln,
            min_value: config.min_value,
            offset: config.offset,
        }
    }
}

impl<'a> StoreStateRef<'a> {
    fn validate(self, store: &'static str, bin_limit: usize) -> Result<(), DDSketchStateError> {
        let invalid = |reason| DDSketchStateError::InvalidStore { store, reason };

        if self.bins.len() > bin_limit {
            return Err(invalid("bin count exceeds max_num_bins"));
        }

        let observed_count = self
            .bins
            .iter()
            .try_fold(0u64, |total, count| total.checked_add(*count));
        if observed_count != Some(self.count) {
            return Err(invalid("bin counts do not sum to the store count"));
        }

        if self.bins.is_empty() {
            if self.count != 0 {
                return Err(invalid("an empty bin array must have a zero count"));
            }
            if self.min_key <= self.max_key {
                return Err(invalid("an empty bin array must have an empty key range"));
            }
            return Ok(());
        }

        if self.min_key > self.max_key {
            return Err(invalid("min_key must not exceed max_key"));
        }

        let first = i64::from(self.min_key) - i64::from(self.offset);
        let last = i64::from(self.max_key) - i64::from(self.offset);
        if first < 0 || last < first || last >= self.bins.len() as i64 {
            return Err(invalid("active key range is outside the bin array"));
        }

        let first = first as usize;
        let last = last as usize;
        if self.bins[..first].iter().any(|count| *count != 0)
            || self.bins[last + 1..].iter().any(|count| *count != 0)
        {
            return Err(invalid("bins outside the active key range must be zero"));
        }

        Ok(())
    }
}

impl Store {
    fn state(&self) -> Option<StoreStateRef<'_>> {
        if self.count == 0 && self.bins.is_empty() {
            return None;
        }
        Some(StoreStateRef {
            bins: &self.bins,
            count: self.count,
            min_key: self.min_key,
            max_key: self.max_key,
            offset: self.offset,
            is_collapsed: self.is_collapsed,
        })
    }

    fn from_validated_state(state: Option<StoreStateRef<'_>>, bin_limit: usize) -> Self {
        let Some(state) = state else {
            return Self::new(bin_limit);
        };
        Self {
            bins: state.bins.to_vec(),
            count: state.count,
            min_key: state.min_key,
            max_key: state.max_key,
            offset: state.offset,
            bin_limit,
            is_collapsed: state.is_collapsed,
        }
    }

    fn merge_validated_state(&mut self, state: Option<StoreStateRef<'_>>) {
        let Some(state) = state else {
            return;
        };
        if state.count == 0 {
            return;
        }
        self.merge_state(state);
    }
}

impl<'a> DDSketchStateRef<'a> {
    fn validate(self) -> Result<u64, DDSketchStateError> {
        self.config.validate()?;
        let bin_limit = self.config.max_num_bins as usize;
        if let Some(store) = self.positive_store {
            store.validate("positive", bin_limit)?;
        }
        if let Some(store) = self.negative_store {
            store.validate("negative", bin_limit)?;
        }

        self.positive_store
            .map_or(0, |store| store.count)
            .checked_add(self.negative_store.map_or(0, |store| store.count))
            .and_then(|count| count.checked_add(self.zero_count))
            .ok_or(DDSketchStateError::CountOverflow)
    }
}

impl DDSketch {
    /// Return a borrowed view of this sketch's exact internal state.
    pub fn state(&self) -> DDSketchStateRef<'_> {
        DDSketchStateRef {
            config: self.config.into(),
            positive_store: self.store.state(),
            negative_store: self.negative_store.state(),
            zero_count: self.zero_count,
            min: self.min,
            max: self.max,
            sum: self.sum,
        }
    }

    /// Restore a sketch from validated borrowed state.
    ///
    /// Store bins are copied once into the returned owned accumulator. Use
    /// [`DDSketch::try_merge_state`] for subsequent rows to avoid constructing
    /// another temporary sketch.
    pub fn try_from_state(state: DDSketchStateRef<'_>) -> Result<Self, DDSketchStateError> {
        state.validate()?;
        let config = state.config.into_config();
        let bin_limit = config.max_num_bins as usize;
        Ok(Self {
            config,
            store: Store::from_validated_state(state.positive_store, bin_limit),
            negative_store: Store::from_validated_state(state.negative_store, bin_limit),
            min: state.min,
            max: state.max,
            sum: state.sum,
            zero_count: state.zero_count,
        })
    }

    /// Merge validated borrowed state directly into this sketch.
    ///
    /// This performs no serialization and does not construct a temporary
    /// `DDSketch` for the source state.
    pub fn try_merge_state(
        &mut self,
        state: DDSketchStateRef<'_>,
    ) -> Result<(), DDSketchStateError> {
        let source_count = state.validate()?;
        let source_config = state.config.into_config();
        if self.config != source_config {
            return Err(DDSketchStateError::IncompatibleConfig);
        }

        let target_count = self
            .store
            .count()
            .checked_add(self.negative_store.count())
            .and_then(|count| count.checked_add(self.zero_count))
            .ok_or(DDSketchStateError::CountOverflow)?;
        target_count
            .checked_add(source_count)
            .ok_or(DDSketchStateError::CountOverflow)?;
        let zero_count = self
            .zero_count
            .checked_add(state.zero_count)
            .ok_or(DDSketchStateError::CountOverflow)?;

        let was_empty = target_count == 0;
        self.store.merge_validated_state(state.positive_store);
        self.negative_store
            .merge_validated_state(state.negative_store);
        self.zero_count = zero_count;

        if was_empty {
            self.min = state.min;
            self.max = state.max;
        } else if source_count != 0 {
            if state.min < self.min {
                self.min = state.min;
            }
            if state.max > self.max {
                self.max = state.max;
            }
        }
        self.sum += state.sum;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn assert_same(expected: &DDSketch, actual: &DDSketch) {
        assert_eq!(expected.count(), actual.count());
        assert_eq!(expected.min(), actual.min());
        assert_eq!(expected.max(), actual.max());
        assert_eq!(expected.sum(), actual.sum());
        for quantile in [0.0, 0.01, 0.5, 0.9, 0.99, 1.0] {
            assert_eq!(
                expected.quantile(quantile).unwrap(),
                actual.quantile(quantile).unwrap()
            );
        }
    }

    #[test]
    fn borrowed_state_round_trips() {
        let mut original = DDSketch::new(Config::new(0.01, 2048, 1.0e-9));
        for (value, count) in [(42.0, 7), (-13.0, 3), (0.0, 5), (1.0e12, 2)] {
            original.add_with_count(value, count);
        }

        let restored = DDSketch::try_from_state(original.state()).unwrap();
        assert_same(&original, &restored);
    }

    #[test]
    fn borrowed_state_merge_matches_sketch_merge() {
        let config = Config::new(0.01, 128, 1.0e-9);
        let mut target = DDSketch::new(config);
        let mut source = DDSketch::new(config);
        for value in [-1.0e100, -100.0, 0.0, 1.0, 1.0e10] {
            target.add_with_count(value, 11);
        }
        for value in [-1.0e80, -10.0, 0.0, 10.0, 1.0e100] {
            source.add_with_count(value, 17);
        }

        let mut expected = target.clone();
        expected.merge(&source).unwrap();
        target.try_merge_state(source.state()).unwrap();
        assert_same(&expected, &target);
    }

    #[test]
    fn randomized_borrowed_state_merges_match_sketch_merges() {
        let mut rng = StdRng::seed_from_u64(42);
        for max_num_bins in [128, 256, 2048] {
            let config = Config::new(0.01, max_num_bins, 1.0e-9);
            for _ in 0..100 {
                let mut target = DDSketch::new(config);
                let mut source = DDSketch::new(config);
                for sketch in [&mut target, &mut source] {
                    for _ in 0..rng.gen_range(0..200) {
                        let sign = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
                        let value = if rng.gen_bool(0.05) {
                            0.0
                        } else {
                            sign * 10.0f64.powf(rng.gen_range(-8.0..100.0))
                        };
                        sketch.add_with_count(value, rng.gen_range(1..100));
                    }
                }

                let mut expected = target.clone();
                expected.merge(&source).unwrap();
                target.try_merge_state(source.state()).unwrap();
                assert_same(&expected, &target);
            }
        }
    }

    #[test]
    fn rejects_incompatible_config() {
        let mut target = DDSketch::new(Config::new(0.01, 2048, 1.0e-9));
        let source = DDSketch::new(Config::new(0.02, 2048, 1.0e-9));
        assert_eq!(
            target.try_merge_state(source.state()),
            Err(DDSketchStateError::IncompatibleConfig)
        );
    }

    #[test]
    fn rejects_inconsistent_store_count() {
        let mut sketch = DDSketch::new(Config::defaults());
        sketch.add(42.0);
        let mut state = sketch.state();
        let mut positive = state.positive_store.unwrap();
        positive.count += 1;
        state.positive_store = Some(positive);

        assert!(matches!(
            DDSketch::try_from_state(state),
            Err(DDSketchStateError::InvalidStore {
                store: "positive",
                reason: "bin counts do not sum to the store count",
            })
        ));
    }
}
