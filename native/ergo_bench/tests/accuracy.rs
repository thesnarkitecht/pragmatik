use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::thread;

#[test]
fn a_fast_wrong_completion_fails_the_benchmark() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let fixture = std::env::temp_dir().join(format!("ergo-quality-{}.json", std::process::id()));
    fs::write(
        &fixture,
        r#"[{"name":"answer","prompt":"answer: ","expected":"correct"}]"#,
    )
    .unwrap();
    let worker = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut client = BufReader::new(stream);
        let mut length = 0;
        loop {
            let mut line = String::new();
            assert!(client.read_line(&mut line).unwrap() > 0);
            if line == "\r\n" {
                break;
            }
            if let Some(v) = line.strip_prefix("Content-Length: ") {
                length = v.trim().parse().unwrap();
            }
        }
        client.read_exact(&mut vec![0; length]).unwrap();
        let body = r#"{"choices":[{"text":"wrong"}],"metrics":{"native_verified_blocks":1,"prompt_lookup_tokens":0},"usage":{}}"#;
        write!(
            client.get_mut(),
            "HTTP/1.0 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    });
    let result = Command::new(env!("CARGO_BIN_EXE_ergo-bench"))
        .env_remove("ERGO_BENCH_WARM_PREFIX")
        .arg(&fixture)
        .args(["1", &addr, "0"])
        .output()
        .unwrap();
    worker.join().unwrap();
    fs::remove_file(fixture).unwrap();
    assert!(String::from_utf8(result.stdout)
        .unwrap()
        .contains(r#""correct":false"#));
    assert!(
        !result.status.success(),
        "Wrong answers must fail the benchmark"
    );
}
