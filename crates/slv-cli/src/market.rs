use serde_json::{json, Value};
use slv_core::{implied_volatility, math::pivoted_qr, IvQuote, OptionType, SlvError, SsviSurface};
use std::fs::File;

fn invalid(e: impl std::fmt::Display) -> SlvError {
    SlvError::InvalidInput(e.to_string())
}

fn number(s: &str) -> Result<Option<f64>, SlvError> {
    let s = s.trim();
    if ["", "na", "n/a", "nan", "null"]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    let v = s.parse::<f64>().map_err(invalid)?;
    if !v.is_finite() {
        return Err(invalid("Infinite numeric input"));
    }
    Ok(Some(v))
}

const FIELDS: [&str; 7] = ["S0", "T", "strike", "bid_c", "ask_c", "bid_p", "ask_p"];
type Row = [Option<f64>; 7];

fn rows(path: &str) -> Result<Vec<Row>, SlvError> {
    let file = File::open(path).map_err(invalid)?;
    let mut rows = Vec::new();
    if path.ends_with(".json") {
        let values: Vec<Value> = serde_json::from_reader(file).map_err(invalid)?;
        for v in values {
            let mut row = [None; 7];
            for (j, key) in FIELDS.iter().enumerate() {
                let value = v
                    .get(key)
                    .ok_or_else(|| invalid(format!("Missing {key}")))?;
                row[j] = match value {
                    Value::Null => None,
                    Value::String(s) => number(s)?,
                    Value::Number(n) => Some(n.as_f64().ok_or_else(|| invalid("Invalid number"))?),
                    _ => return Err(invalid("Expected a numeric quote")),
                };
            }
            rows.push(row);
        }
    } else {
        let mut rdr = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(file);
        let hdr = rdr.headers().map_err(invalid)?;
        let mut idx = [0; 7];
        for (j, key) in FIELDS.iter().enumerate() {
            if hdr.iter().filter(|k| k == key).count() != 1 {
                return Err(invalid(format!("Expected exactly one {key} column")));
            }
            idx[j] = hdr
                .iter()
                .position(|k| k == *key)
                .ok_or_else(|| invalid(key))?;
        }
        for record in rdr.records() {
            let record = record.map_err(invalid)?;
            let mut row = [None; 7];
            for (j, k) in idx.iter().enumerate() {
                row[j] = number(&record[*k])?;
            }
            rows.push(row);
        }
    }
    Ok(rows)
}

pub fn fit(path: &str) -> Result<(SsviSurface, Value), SlvError> {
    let input = rows(path)?;
    let n = input.len();
    let (mut missing, mut illiquid) = (0, 0);
    let mut chain = Vec::new();
    let mut context = None;
    for row in input {
        let [Some(s), Some(t), Some(k), Some(bc), Some(ac), Some(bp), Some(ap)] = row else {
            missing += 1;
            continue;
        };
        if s <= 0.0 || t <= 0.0 || k <= 0.0 || bc < 0.0 || bp < 0.0 || ac < bc || ap < bp {
            return Err(invalid(
                "Nonpositive market coordinates or crossed/negative quote",
            ));
        }
        if context.replace((s, t)).is_some_and(|st| st != (s, t)) {
            return Err(invalid("Expected a single spot and expiry"));
        }
        if bc == 0.0 || bp == 0.0 {
            illiquid += 1;
            continue;
        }
        chain.push((k, 0.5 * (bc + ac), 0.5 * (bp + ap)));
    }
    let (spot, t) = context.ok_or_else(|| invalid("Empty chain"))?;
    chain.sort_by(|a, b| a.0.total_cmp(&b.0));
    if chain.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(invalid("Duplicate strike"));
    }
    // C-P = S exp(-qT) - K exp(-rT). Scale both axes by spot.
    let design = chain
        .iter()
        .flat_map(|(k, _, _)| [1.0, -k / spot])
        .collect();
    let rhs = chain.iter().map(|(_, c, p)| (c - p) / spot).collect();
    let discounts = pivoted_qr(design, rhs, 2)?;
    if discounts.iter().any(|d| *d <= 0.0) {
        return Err(invalid("Nonpositive discount factor"));
    }
    let (r, q) = (-discounts[1].ln() / t, -discounts[0].ln() / t);
    let forward = spot * discounts[0] / discounts[1];
    let mut quotes = Vec::new();
    for &(k, c, p) in &chain {
        let (price, side) = if k < forward {
            (p, OptionType::Put)
        } else {
            (c, OptionType::Call)
        };
        let iv = implied_volatility(price, spot, k, r, q, t, side)?;
        quotes.push(IvQuote {
            expiry: t,
            strike: k,
            implied_vol: iv,
        });
    }
    let fit = SsviSurface::calibrate(spot, r, q, &quotes)?;
    let arb = fit.check_arbitrage();
    let mut sse = 0.0;
    let mut max_error = 0.0_f64;
    for qt in &quotes {
        let e = fit.implied_vol(qt.strike, t)? - qt.implied_vol;
        sse += e * e;
        max_error = max_error.max(e.abs());
    }
    let (theta, slope) = fit.theta_and_deriv(t);
    let (phi, dphi) = fit.phi_and_deriv(theta);
    let stats = json!({"rows":n,"missing":missing,"zero_bid":illiquid,"used":chain.len(),
        "spot":spot,"expiry":t,"r":r,"q":q,"forward":forward,"rho":fit.rho,"gamma":fit.gamma,
        "eta":fit.eta,"theta":theta,"slope":slope,"phi":phi,"dphi":dphi,
        "iv_rmse":(sse/quotes.len() as f64).sqrt(),"max_iv_error":max_error,
        "atm_iv":fit.implied_vol(forward,t)?,"atm_local_vol":fit.local_vol(forward,t)?,
        "min_g":arb.min_g_density,"min_dw_dt":arb.min_dw_dt,"arbitrage_free":arb.is_arbitrage_free});
    Ok((fit, stats))
}

pub fn replay(chain: &str, history: &str, dump: Option<String>) -> Result<String, SlvError> {
    use slv_core::replay::PhoenixBook;
    use std::io::{BufWriter, Write};

    let (surface, fit) = fit(chain)?;
    let mut rdr = csv::Reader::from_path(history).map_err(invalid)?;
    let hdr = rdr.headers().map_err(invalid)?;
    if hdr.get(0) != Some("date")
        || hdr.len() < 4
        || hdr.iter().collect::<std::collections::HashSet<_>>().len() != hdr.len()
    {
        return Err(invalid(
            "Expected date followed by distinct industry columns",
        ));
    }
    let mut levels = vec![vec![1.0]; hdr.len() - 1];
    let mut shocks = Vec::new();
    let mut years = Vec::new();
    let mut last = 0_u32;
    for row in rdr.records() {
        let row = row.map_err(invalid)?;
        let date = row[0].parse::<u32>().map_err(invalid)?;
        let (yr, month, day) = (date / 10000, date / 100 % 100, date % 100);
        let days = match month {
            2 if yr % 4 == 0 && (yr % 100 != 0 || yr % 400 == 0) => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            1..=12 => 31,
            _ => 0,
        };
        if date <= last || row[0].len() != 8 || day == 0 || day > days {
            return Err(invalid("Expected increasing YYYYMMDD dates"));
        }
        years.push(yr);
        last = date;
        for (col, v) in levels.iter_mut().zip(row.iter().skip(1)) {
            let r = number(v)?.ok_or_else(|| invalid("Missing return breaks path continuity"))?;
            if r <= -1.0 {
                return Err(invalid("Return must exceed -100%"));
            }
            shocks.push(-r.ln_1p());
            col.push(col[col.len() - 1] * (1.0 + r));
        }
    }
    let assets = levels.len();
    let book = PhoenixBook::new(levels)?;
    let mut vol = vec![0.0; shocks.len()];
    let mut pay = vec![0.0; book.scenarios()];

    let workers = slv_core::default_num_threads().min(7).min(assets);
    let block = assets.div_ceil(workers);
    let times = [
        measure(&mut vol, block * (shocks.len() / assets), |start, out| {
            surface.local_vol_strip(surface.expiries[0], &shocks[start..start + out.len()], out)
        })?,
        measure(
            &mut pay,
            block * (book.scenarios() / assets),
            |start, out| book.evaluate_range(start / (book.scenarios() / assets), out),
        )?,
    ];
    if let Some(path) = dump {
        let mut file = BufWriter::new(File::create_new(path).map_err(invalid)?);
        for v in vol.iter().chain(&pay) {
            file.write_all(&v.to_le_bytes()).map_err(invalid)?;
        }
        file.flush().map_err(invalid)?;
    }
    Ok(
        json!({"workers":assets.div_ceil(block),"block":block,"market":fit,"dupire":vol.len(),"phoenix":pay.len(),"times_ms":times,
        "mean_local_vol":vol.iter().sum::<f64>()/vol.len() as f64,
        "cash_inference":uncertainty(&pay,&years[..pay.len()/assets])})
        .to_string(),
    )
}

// Each sample spans the earliest worker start through the last worker finish.
// The same partitions and clock boundaries are used in the pthread reference.
fn measure(
    out: &mut [f64],
    chunk: usize,
    kernel: impl Fn(usize, &mut [f64]) -> Result<(), SlvError> + Sync,
) -> Result<Vec<f64>, SlvError> {
    use std::time::Instant;
    const WARM: usize = 64;
    const RUNS: usize = 9;
    let barrier = std::sync::Barrier::new(out.len().div_ceil(chunk));
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let sync = &barrier;
        let kernel = &kernel;
        for (i, part) in out.chunks_mut(chunk).enumerate() {
            handles.push(scope.spawn(move || {
                let mut spans = Vec::with_capacity(RUNS);
                let mut status = Ok(());
                for run in 0..WARM + RUNS {
                    sync.wait();
                    let start = Instant::now();
                    let result = kernel(i * chunk, part);
                    std::hint::black_box(&part);
                    let end = Instant::now();
                    status = status.and(result);
                    if run >= WARM {
                        spans.push((start, end));
                    }
                }
                status.map(|_| spans)
            }));
        }
        let spans = handles
            .into_iter()
            .map(|h| h.join().map_err(|_| invalid("Replay worker failed"))?)
            .collect::<Result<Vec<_>, _>>()?;
        let mut times = Vec::new();
        for i in 0..RUNS {
            let start = spans
                .iter()
                .map(|s| s[i].0)
                .min()
                .ok_or_else(|| invalid("No workers"))?;
            let end = spans
                .iter()
                .map(|s| s[i].1)
                .max()
                .ok_or_else(|| invalid("No workers"))?;
            times.push((end - start).as_secs_f64() * 1000.0);
        }
        Ok(times)
    })
}

// Intercept-only inference on the basket mean per start, not on individual notes.
fn uncertainty(pay: &[f64], years: &[u32]) -> Value {
    let n = years.len();
    if n < 2 {
        return Value::Null;
    }
    let count = n as f64;
    let assets = pay.len() / n;
    let mut means = vec![0.0; n];
    for basket in pay.chunks_exact(n) {
        for (v, x) in means.iter_mut().zip(basket) {
            *v += *x;
        }
    }
    let mean = means.iter().sum::<f64>() / (assets as f64 * count);
    for v in &mut means {
        *v = *v / assets as f64 - mean;
    }
    let ss = means.iter().map(|x| x * x).sum::<f64>();
    let hc0 = ss.sqrt() / count;
    let h = 1.0 - 1.0 / count;
    let mut cr = [0.0; 3];
    let mut g = 0;
    let mut i = 0;
    for cluster in years.chunk_by(|a, b| a == b) {
        let len = cluster.len();
        let score = means[i..i + len].iter().sum::<f64>() / count;
        let residual = 1.0 - len as f64 / count;
        if residual > 0.0 {
            cr[0] += score * score;
            cr[1] += score * score / residual;
            cr[2] += (score / residual).powi(2);
        }
        i += len;
        g += 1;
    }
    let clusters = if g > 1 {
        let factor = g as f64 / (g - 1) as f64;
        Some([
            (cr[0] * factor).sqrt(),
            cr[1].sqrt(),
            (cr[2] / factor).sqrt(),
        ])
    } else {
        None
    };
    let lags = 251.min(n - 1);
    let mut long_run = ss;
    for lag in 1..=lags {
        let cross = means[lag..]
            .iter()
            .zip(&means)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        long_run += 2.0 * (1.0 - lag as f64 / (lags + 1) as f64) * cross;
    }
    let bootstrap = if n > 252 {
        let mut rng = slv_core::Xoshiro256PlusPlus::new(42);
        let mut prefix = Vec::with_capacity(n * 2 + 1);
        prefix.push(0.0);
        for x in means.iter().chain(&means) {
            prefix.push(prefix[prefix.len() - 1] + x);
        }
        let (mut avg, mut m2) = (0.0, 0.0);
        for r in 1..=1024 {
            let mut sum = 0.0;
            for j in (0..n).step_by(252) {
                let start = (rng.next_uniform_open() * count) as usize;
                sum += prefix[start + 252.min(n - j)] - prefix[start];
            }
            let diff = sum / count - avg;
            avg += diff / r as f64;
            m2 += diff * (sum / count - avg);
        }
        Some((m2 / 1023.0).sqrt())
    } else {
        None
    };
    json!({"starts":n,"start_years":g,"mean":mean,
        "hc0_to_hc3":[hc0,hc0/h.sqrt(),hc0/h.sqrt(),hc0/h],
        "crv1_to_crv3":clusters,"hac_lags":lags,"hac":long_run.max(0.0).sqrt()/count,
        "circular_block_bootstrap":bootstrap})
}
