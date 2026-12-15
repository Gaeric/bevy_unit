//! Headless single-substep residual scan or fixed-budget continuous GPU ticks.

mod fixture;
use fixture::Fixture;
#[path = "../../tests/support/tinynedo_potential.rs"]
mod potential;
mod realtime;
mod runner;

use bevy::{prelude::*, render::renderer::RenderAdapterInfo};
use bevy_cloth::ClothSolver;

const TARGETS: [f64; 2] = [0.10, 0.01];
const SOLVERS: [ClothSolver; 2] = [ClothSolver::Vbd, ClothSolver::TinyNedoV3];

// Replay prefixes from the same initial state. Never assume monotone convergence
// (a binary search over budgets would miss an earlier crossing).
fn curve(
    app: &mut App,
    fixture: &Fixture,
    solver: ClothSolver,
    limit: u32,
    r0: f64,
    show: bool,
) -> Vec<f64> {
    let mut values = vec![r0];
    for k in 1..=limit {
        let (points, _) = runner::solve(app, fixture, solver, k, false);
        let r = fixture.residual(&points);
        if show {
            println!(
                "curve {solver:?} K={k} rms_N={r:.8e} relative={:.6e}",
                r / r0
            );
        }
        values.push(r);
    }
    values
}

fn first_crossing(values: &[f64], target: f64) -> Option<u32> {
    values.iter().position(|&r| r <= target).map(|k| k as u32)
}

struct Measurement {
    first_k: u32,
    worst_residual: f64,
    median_ms: Option<f64>,
}

fn measure(
    app: &mut App,
    fixture: &Fixture,
    solver: ClothSolver,
    k: u32,
    target: f64,
    repeats: usize,
) -> Measurement {
    // Warm the selected workload and timestamp machinery; don't report this sample.
    runner::solve(app, fixture, solver, k, true);
    let mut samples = Vec::with_capacity(repeats);
    let mut worst_residual = 0.0_f64;
    for _ in 0..repeats {
        let (points, ms) = runner::solve(app, fixture, solver, k, true);
        let r = fixture.residual(&points);
        assert!(
            r <= target,
            "{solver:?} K={k}: replay residual {r:e} exceeds {target:e}"
        );
        worst_residual = worst_residual.max(r);
        if let Some(ms) = ms {
            samples.push(ms);
        }
    }
    let median = if samples.is_empty() {
        None
    } else {
        assert_eq!(samples.len(), repeats, "incomplete GPU timing series");
        samples.sort_by(f64::total_cmp);
        Some(samples[samples.len() / 2]) // repeats is odd
    };
    Measurement {
        first_k: k,
        worst_residual,
        median_ms: median,
    }
}

fn main() -> Result<(), String> {
    let usage = "usage: cloth-solve-bench [max_iterations: 1..64] [odd_repeats: 1..99] [--medium | --high-res] [--curve]";
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--realtime") {
        return realtime::run(&args[1..]);
    }
    let show_curve = args.iter().any(|s| s == "--curve");
    let medium = args.iter().any(|s| s == "--medium");
    let high_res = args.iter().any(|s| s == "--high-res");
    if medium && high_res {
        return Err(usage.into());
    }
    let mut args = args
        .into_iter()
        .filter(|s| !matches!(s.as_str(), "--curve" | "--medium" | "--high-res"));
    let limit = args.next().unwrap_or_else(|| "16".into());
    if limit == "--help" || limit == "-h" {
        println!(
            "{usage}\nDefaults: 16 iterations, 5 timed replays per target.\n{}",
            realtime::USAGE
        );
        return Ok(());
    }
    let limit: u32 = limit.parse().map_err(|_| usage)?;
    let repeats: usize = args
        .next()
        .unwrap_or_else(|| "5".into())
        .parse()
        .map_err(|_| usage)?;
    if !(1..=64).contains(&limit)
        || !(1..=99).contains(&repeats)
        || repeats % 2 == 0
        || args.next().is_some()
    {
        return Err(usage.into());
    }

    let mut app = runner::app(potential::DT);
    let adapter = app.world().resource::<RenderAdapterInfo>();
    println!(
        "adapter={} backend={:?} driver={} {}; max_iterations={limit} repeats={repeats}",
        adapter.name, adapter.backend, adapter.driver, adapter.driver_info
    );
    let (name, fixture) = if high_res {
        ("high-res", Fixture::grid(200))
    } else if medium {
        ("medium", Fixture::grid(64))
    } else {
        ("micro", Fixture::micro())
    };
    let r0 = fixture.residual(&fixture.initial);
    assert!(r0 > 0.0, "benchmark requires a nonzero initial force");
    println!(
        "fixture={name} vertices={} triangles={} pins={} zero gravity, dt={} s, K=0 rms_N={r0:.8e}",
        fixture.rest.len(),
        fixture.triangles.len(),
        fixture.pins.len(),
        potential::DT
    );
    let curves = SOLVERS.map(|solver| curve(&mut app, &fixture, solver, limit, r0, show_curve));
    println!(
        "\nTarget   Target (N)  Solver          First K   Max RMS (N)  Median GPU (ms)  Time / VBD"
    );
    println!(
        "------  -----------  ------------  ---------  ------------  ---------------  ----------"
    );
    for fraction in TARGETS {
        let target = fraction * r0;
        let percent = format!("{:.0}%", fraction * 100.0);
        let mut vbd_ms = None;
        for (solver, values) in SOLVERS.into_iter().zip(&curves) {
            let name = match solver {
                ClothSolver::Vbd => "VBD",
                ClothSolver::TinyNedoV3 => "tinyNeDO v3",
                _ => unreachable!(),
            };
            let Some(k) = first_crossing(values, target) else {
                println!(
                    "{percent:>6}  {target:>11.4e}  {name:<12}  {:>9}  {:>12}  {:>15}  {:>10}",
                    format!(">{limit}"),
                    "-",
                    "-",
                    "-"
                );
                continue;
            };
            let m = measure(&mut app, &fixture, solver, k, target, repeats);
            if solver == ClothSolver::Vbd {
                vbd_ms = m.median_ms;
            }
            let ms = m
                .median_ms
                .map_or_else(|| "unavailable".into(), |t| format!("{t:.4}"));
            let ratio = match (m.median_ms, vbd_ms) {
                (Some(t), Some(base)) => format!("{:.2}x", t / base),
                _ => "-".into(),
            };
            println!(
                "{percent:>6}  {target:>11.4e}  {name:<12}  {:>9}  {:>12.4e}  {ms:>15}  {ratio:>10}",
                m.first_k, m.worst_residual
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_first_crossing_even_if_later_sweeps_regress() {
        let values = [1.0, 0.3, 0.1, 0.4, 0.04];
        assert_eq!(first_crossing(&values, 0.1), Some(2));
        assert_eq!(first_crossing(&values, 0.01), None);
    }
}
