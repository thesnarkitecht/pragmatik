//! Sequential, paired benchmarks against the live OpenAI-compatible Ergo server.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn post(server: &str, route: &str, payload: &Value) -> Result<Value> {
    let body = serde_json::to_vec(payload)?;
    let mut socket = TcpStream::connect(server)?;
    socket.set_read_timeout(Some(Duration::from_secs(360)))?;
    socket.set_write_timeout(Some(Duration::from_secs(15)))?;
    write!(socket, "POST {route} HTTP/1.0\r\nHost: {server}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())?;
    socket.write_all(&body)?;
    let mut response = String::new();
    socket.read_to_string(&mut response)?;
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .ok_or("Incomplete HTTP response")?;
    let status = headers.lines().next().ok_or("Missing HTTP status")?;
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("{status}: {body}").into());
    }
    Ok(serde_json::from_str(body)?)
}

fn code(text: &str) -> &str {
    let s = text.trim();
    match s
        .strip_prefix("```python")
        .or_else(|| s.strip_prefix("```"))
    {
        Some(rest) if rest.starts_with(['\r', '\n']) => {
            rest.trim().strip_suffix("```").unwrap_or(rest).trim()
        }
        _ => s,
    }
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let cases_path = args
        .next()
        .ok_or("Usage: ergo-bench CASES.json [TRIALS] [HOST:PORT] [COPY_WIDTHS]")?;
    let trials: u32 = args.next().as_deref().unwrap_or("3").parse()?;
    let server = args.next().unwrap_or_else(|| "127.0.0.1:8200".to_owned());
    let mut profiles = Vec::new();
    for item in args.next().unwrap_or_else(|| "0,31".into()).split(',') {
        let (width, kernel) = item.split_once('/').unwrap_or((item, "default"));
        let cap = width.parse::<u32>()?;
        if cap > 63 {
            return Err("Copy width exceeds 63".into());
        }
        let boundary = match kernel {
            "default" => None,
            "base" => Some(false),
            "fused" => Some(true),
            _ => return Err("Unknown boundary kernel".into()),
        };
        profiles.push((cap, boundary));
    }
    if trials == 0 || args.next().is_some() {
        return Err("Provide a positive trial count and one optional host:port".into());
    }
    let cases: Vec<Value> = serde_json::from_slice(&fs::read(cases_path)?)?;
    let warm_prefix = env::var("ERGO_BENCH_WARM_PREFIX").as_deref() == Ok("1");
    let mut reference = HashMap::new();
    let mut failed = false;
    for trial in 0..trials {
        for (i, _) in cases.iter().enumerate() {
            let case = &cases[if trial % 2 == 0 {
                i
            } else {
                cases.len() - 1 - i
            }];
            let name = case["name"].as_str().ok_or("Missing case name")?;
            let chat = case["chat"].as_str();
            for j in 0..profiles.len() {
                let (width, boundary) = profiles[(j + trial as usize + i) % profiles.len()];
                let enabled = width > 0;
                let mut payload = json!({"model":"Amazon-FMR/Ergo", "temperature":0, "max_tokens":case["max_tokens"].as_u64().unwrap_or(96), "prompt_lookup":enabled});
                if let Some(value) = boundary {
                    payload["fuse_expert_boundary"] = json!(value);
                }
                if enabled {
                    payload["prompt_lookup_tokens"] = json!(width);
                }
                let route = if let Some(prompt) = chat {
                    payload["messages"] = json!([{"role":"user","content":prompt}]);
                    "/v1/chat/completions"
                } else {
                    payload["prompt"] = json!(case["prompt"].as_str().ok_or("Missing prompt")?);
                    "/v1/completions"
                };
                if warm_prefix && j == 0 {
                    let mut seed = payload.clone();
                    seed["max_tokens"] = json!(1);
                    post(&server, route, &seed)?;
                }
                let start = Instant::now();
                let result = post(&server, route, &payload)?;
                let wall_s = start.elapsed().as_secs_f64();
                let choice = &result["choices"][0];
                let answer = if chat.is_some() {
                    &choice["message"]["content"]
                } else {
                    &choice["text"]
                }
                .as_str()
                .ok_or("Missing text")?;
                let metrics = &result["metrics"];
                if metrics["native_verified_blocks"].as_u64().unwrap_or(0) == 0 {
                    return Err("Worker did not verify any block with Rust".into());
                }
                if let Some(requested) = boundary {
                    if metrics["fuse_expert_boundary"].as_bool() != Some(requested) {
                        return Err("Wrong Metal kernel served".into());
                    }
                }
                let same = reference
                    .entry(name.to_owned())
                    .or_insert_with(|| answer.to_owned())
                    == answer;
                let correct = case["expected"]
                    .as_str()
                    .map(|expected| code(answer) == expected.trim());
                failed |= !same || correct == Some(false);
                let row = json!({"trial":trial+1,"warm_prefix":warm_prefix,"task":name,"lookup":enabled,"copy_tokens":width,"text":answer,"same_text":same,
                    "correct":correct,
                    "wall_s":wall_s,"usage":result["usage"],"metrics":metrics});
                let mut stdout = io::stdout().lock();
                writeln!(stdout, "{row}")?;
                stdout.flush()?;
            }
        }
    }
    if failed {
        return Err("Output changed or failed the expected-answer check".into());
    }
    Ok(())
}
