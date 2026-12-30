// Copyright 2026 The conversation-pauses authors
// SPDX-License-Identifier: Apache-2.0

//! Replays one recorded day of agent sessions through `ExpectedDemandEstimator` (ai-dynamo/dynamo#21540).
//!
//! Copy this file to lib/router/admission/examples/ and make calls.csv with session_calls.py, then:
//!
//!     cargo run --release -p dynamo-admission --example replay_sessions -- calls.csv 1200 3600 7200 86400
//!
//! The numbers are session expiries in seconds; everything else stays at its default. For each expiry it prints:
//!
//! - how many of the turns that a returning person opens find their session forgotten;
//! - the expected demand as a share of the tokens that sessions bring back within the next hour, and later that
//!   day. The day is known, so those are counted, not estimated: for every session that does call again, its
//!   longest prompt so far. All are averages of a reading every 5 minutes from 10:00 to 16:00 UTC.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use dynamo_admission::ramp_meter::{ExpectedDemandEstimator, RampMeterConfig};

const HOUR_MS: u64 = 3_600_000;
const STEP_MS: u64 = 300_000;

struct Call {
    start_ms: u64,
    session: String,
    prompt_tokens: u64,
    opens_turn: bool,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, expiries) = args
        .split_first()
        .expect("usage: replay_sessions CALLS.csv EXPIRY_SECONDS...");
    let text = std::fs::read_to_string(path).expect("cannot read the calls");
    let calls: Vec<Call> = text
        .lines()
        .map(|line| {
            let mut fields = line.split(',');
            let mut next = || fields.next().expect("four fields per line");
            Call {
                start_ms: next().parse().unwrap(),
                session: next().to_string(),
                prompt_tokens: next().parse().unwrap(),
                opens_turn: next() == "1",
            }
        })
        .collect();
    let readings: Vec<u64> = (10 * HOUR_MS..=16 * HOUR_MS)
        .step_by(STEP_MS as usize)
        .collect();
    let within_hour = tokens_needed(&calls, &readings, HOUR_MS);
    let that_day = tokens_needed(&calls, &readings, 24 * HOUR_MS);
    println!("           returning people,   expected / needed   expected / needed");
    println!("expiry, s         forgotten       within an hour      later that day");
    for expiry in expiries {
        let expiry: u64 = expiry.parse().expect("an expiry in seconds");
        let (forgotten, returned, expected) = replay(&calls, &readings, expiry);
        println!(
            "{expiry:>9} {:>16.1}% {:>19.0}% {:>18.0}%",
            100.0 * forgotten as f64 / returned as f64,
            100.0 * expected / within_hour,
            100.0 * expected / that_day,
        );
    }
}

/// Runs the whole day through one estimator: forgotten returns, all returns, mean expected demand.
fn replay(calls: &[Call], readings: &[u64], expiry: u64) -> (u64, u64, f64) {
    let config = RampMeterConfig {
        enabled: true,
        capacity_tokens: 1,
        session_expiry: Some(Duration::from_secs(expiry)),
        ..Default::default()
    };
    let mut estimator = ExpectedDemandEstimator::new(&config).expect("a valid config");
    let mut seen: HashSet<&str> = HashSet::new();
    let mut readings_left = readings.iter().copied().peekable();
    let (mut forgotten, mut returned, mut expected) = (0, 0, 0.0);
    for call in calls {
        while let Some(at) = readings_left.next_if(|&at| at <= call.start_ms) {
            expected += estimator.expected_demand_tokens(Duration::from_millis(at));
        }
        let now = Duration::from_millis(call.start_ms);
        estimator.advance(now);
        if !seen.insert(&call.session) && call.opens_turn {
            returned += 1;
            forgotten += u64::from(!estimator.is_known_session(&call.session));
        }
        estimator.observe_call(&call.session, call.prompt_tokens, now);
    }
    (forgotten, returned, expected / readings.len() as f64)
}

/// Mean over the readings: the longest prompt so far of every session that calls again within `horizon_ms`.
fn tokens_needed(calls: &[Call], readings: &[u64], horizon_ms: u64) -> f64 {
    let mut last: HashMap<&str, (u64, u64)> = HashMap::new();
    let mut sum = 0.0;
    for call in calls {
        let longest = match last.get(call.session.as_str()) {
            Some(&(previous_ms, longest)) => {
                let waiting = |at: &&u64| {
                    (previous_ms..call.start_ms).contains(*at) && call.start_ms <= **at + horizon_ms
                };
                sum += readings.iter().filter(waiting).count() as f64 * longest as f64;
                longest.max(call.prompt_tokens)
            }
            None => call.prompt_tokens,
        };
        last.insert(&call.session, (call.start_ms, longest));
    }
    sum / readings.len() as f64
}
