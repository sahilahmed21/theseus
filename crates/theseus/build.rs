//! The worker's `hello` carries the git sha it was built from (ARCHITECTURE 4.2).
fn main() {
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../../.git/refs");
    let sha = std::process::Command::new("git").args(["rev-parse", "--short=12", "HEAD"]).output();
    let sha = sha.ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
    println!("cargo:rustc-env=THESEUS_BUILD={}", sha.as_deref().unwrap_or("unknown"));
}
