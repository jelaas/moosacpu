//! moosacpu — CPU heat load-tester with a top-like per-CPU display.
//!
//! * zero external crate dependencies; static musl build (see README.md)
//! * one pinned worker thread per CPU, on every CPU except the display CPU.
//!   The display CPU is never CPU 0 when the system has more than one CPU,
//!   so CPU 0 always participates in the load test.
//! * workers burn every part of the core to maximise heat: the FPU
//!   (AVX-512 / AVX2+FMA / scalar mul_add), the integer ALUs and the
//!   L1/L2 cache.
//! * top-like grid, refreshed once per second, showing per CPU:
//!     - clock speed in GHz with one decimal
//!     - temperature in °C
//!     - temperature trend: '+' rising, '-' falling, '=' steady
//!     - clock in red when the CPU is running below its maximum clock
//!     - temperature colour-coded against the CPU's critical temperature
//! * space = start/stop the load test, q or Ctrl-C = quit
//!
//! Everything the kernel offers is reached through a handful of syscalls
//! declared directly below — no libc crate, no termios crate, nothing.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

// ------------------------------------------------------------------ FFI ----

type CInt = i32;

const TCSANOW: CInt = 0;
const ICANON: u32 = 0o0000002;
const ECHO: u32 = 0o0000010;
const ISIG: u32 = 0o0000001;
const VMIN: usize = 6;
const VTIME: usize = 5;
const POLLIN: i16 = 0x0001;
const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;
const SIGINT: CInt = 2;
const SIGTERM: CInt = 15;

// asm-generic value; correct for x86_64, aarch64, riscv64 and loongarch64
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "loongarch64"
))]
const TIOCGWINSZ: u64 = 0x5413;
#[cfg(target_arch = "powerpc64")]
const TIOCGWINSZ: u64 = 0x4008_7468;

// Layout matches the kernel `struct termios` on every supported target:
// 4 × u32 flags, c_line byte, c_cc array. We only ever touch indices
// VMIN/VTIME which live inside the first 19 entries.
#[derive(Clone, Copy)]
#[repr(C)]
struct Termios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; 32],
    c_ispeed: u32,
    c_ospeed: u32,
}

#[repr(C)]
struct Winsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

#[repr(C)]
struct PollFd {
    fd: CInt,
    events: i16,
    revents: i16,
}

extern "C" {
    fn tcgetattr(fd: CInt, t: *mut Termios) -> CInt;
    fn tcsetattr(fd: CInt, actions: CInt, t: *const Termios) -> CInt;
    fn ioctl(fd: CInt, request: u64, ...) -> CInt;
    fn sched_setaffinity(pid: CInt, len: usize, mask: *const u64) -> CInt;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: CInt) -> CInt;
    fn read(fd: CInt, buf: *mut std::ffi::c_void, count: usize) -> isize;
    fn signal(signum: CInt, handler: usize) -> usize;
}

// ------------------------------------------------------------ signals ------

static QUIT: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: CInt) {
    // Store to a relaxed atomic: compiles to a single plain store, safe
    // enough for a signal handler.
    QUIT.store(true, Ordering::Relaxed);
}

// ------------------------------------------------------ sysfs discovery -----

fn discover_cpus() -> Vec<usize> {
    let mut cpus = Vec::new();
    if let Ok(dir) = fs::read_dir("/sys/devices/system/cpu") {
        for entry in dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix("cpu") {
                if let Ok(n) = rest.parse::<usize>() {
                    cpus.push(n);
                }
            }
        }
    }
    cpus.sort_unstable();
    cpus
}

fn cpu_online(cpu: usize) -> bool {
    match fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/online")) {
        Ok(s) => s.trim() == "1",
        Err(_) => true, // no "online" file: assume online
    }
}

fn read_f64(path: &str) -> Option<f64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

// Xen domU (and other guests) expose no cpufreq sysfs, but /proc/cpuinfo
// still reports the nominal "cpu MHz" and "physical id" per processor. Use
// them as a fallback so the grid shows a speed instead of "--", and so
// package-level temperatures (e.g. IPMI "CPU1 Temp") can be shown for the
// CPUs of the right socket on multi-package machines. Note: the MHz value
// is static in a guest, so the "below max clock" (red) indicator cannot
// work there.
struct Cpuinfo {
    ghz: HashMap<usize, f64>,   // cpu -> nominal GHz (from "cpu MHz")
    pkg: HashMap<usize, usize>, // cpu -> package index (from "physical id")
}

fn read_cpuinfo() -> Cpuinfo {
    let mut info = Cpuinfo {
        ghz: HashMap::new(),
        pkg: HashMap::new(),
    };
    let Ok(text) = fs::read_to_string("/proc/cpuinfo") else {
        return info;
    };
    let mut current: Option<usize> = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("processor") {
            current = rest.split(':').nth(1).and_then(|v| v.trim().parse().ok());
        } else if let Some(rest) = line.strip_prefix("cpu MHz") {
            let mhz = rest.split(':').nth(1).and_then(|v| v.trim().parse::<f64>().ok());
            if let (Some(cpu), Some(mhz)) = (current, mhz) {
                info.ghz.insert(cpu, mhz / 1000.0);
            }
        } else if let Some(rest) = line.strip_prefix("physical id") {
            let pkg = rest
                .split(':')
                .nth(1)
                .and_then(|v| v.trim().parse::<usize>().ok());
            if let (Some(cpu), Some(pkg)) = (current, pkg) {
                info.pkg.insert(cpu, pkg);
            }
        }
    }
    info
}

// ------------------------------------------------------------- pinning -----

fn pin_to_cpu(cpu: usize) -> bool {
    // 1024-bit CPU mask (128 bytes): plenty for any Debian kernel. The
    // kernel zero-extends shorter masks, so this is always safe.
    let mut mask = [0u64; 16];
    mask[cpu / 64] |= 1u64 << (cpu % 64);
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) == 0 }
}

// ---------------------------------------------------------- temperature ----

#[derive(Default)]
struct Sensors {
    core: HashMap<usize, f64>, // per-core temperature (°C)
    pkg: HashMap<usize, f64>,  // per-package temperature (°C), keyed by package index
    max: Option<f64>,          // discovered critical / max temperature (°C)
}

impl Sensors {
    // Per-core temperature if available; otherwise the temperature of the
    // package this CPU belongs to (from /proc/cpuinfo "physical id"); as a
    // last resort, a single package sensor is shown for every CPU.
    fn temp_of(&self, cpu: usize, pkg: Option<usize>) -> Option<f64> {
        self.core.get(&cpu).copied().or_else(|| {
            pkg.and_then(|p| self.pkg.get(&p).copied())
                .or_else(|| {
                    if self.pkg.len() == 1 {
                        self.pkg.values().next().copied()
                    } else {
                        None
                    }
                })
        })
    }

    fn has_temps(&self) -> bool {
        !self.core.is_empty() || !self.pkg.is_empty()
    }

    fn tmax(&self) -> Option<f64> {
        if self.has_temps() {
            Some(self.max.unwrap_or(100.0))
        } else {
            None
        }
    }
}

fn parse_core_label(label: &str) -> Option<usize> {
    let l = label.trim();
    if let Some(rest) = l.strip_prefix("Core ") {
        rest.trim().parse().ok()
    } else if let Some(rest) = l.strip_prefix("core ") {
        rest.trim().parse().ok()
    } else {
        None
    }
}

// Package-level temperature labels come in several flavours:
//   "Package id 0" (coretemp) -> package 0
//   "CPU1 Temp" (ipmi_si/BMC) -> package 0 (CPU numbers are 1-based)
//   "Tctl" / "Tdie" / "CCD..." (AMD) -> a sequential anonymous index
fn parse_pkg_label(label: &str, anon: &mut usize) -> Option<usize> {
    let l = label.trim().to_lowercase();
    if let Some(rest) = l.strip_prefix("package") {
        // "package id 0"
        return rest
            .split_whitespace()
            .last()
            .and_then(|v| v.parse().ok());
    }
    if let Some(rest) = l.strip_prefix("cpu") {
        // "cpu1 temp", "cpu 2 temp", ...
        let digits: String = rest
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(n) = digits.parse::<usize>() {
            return Some(n.saturating_sub(1));
        }
    }
    if l.contains("tctl") || l.contains("tdie") || l.contains("ccd") {
        let i = *anon;
        *anon += 1;
        return Some(i);
    }
    None
}

fn collect_sensors() -> Sensors {
    let mut s = Sensors::default();
    let mut crits: Vec<f64> = Vec::new();

    // hwmon: coretemp (Intel), k10temp/zenpower (AMD) etc.
    if let Ok(dir) = fs::read_dir("/sys/class/hwmon") {
        for hwmon in dir.flatten() {
            let base = hwmon.path();
            let name = fs::read_to_string(base.join("name")).unwrap_or_default();
            let name = name.trim().to_lowercase();

            let mut labeled: Vec<(usize, String, f64)> = Vec::new();
            let mut unlabeled: Vec<(usize, f64)> = Vec::new();

            if let Ok(files) = fs::read_dir(&base) {
                for f in files.flatten() {
                    let fname = f.file_name().to_string_lossy().into_owned();
                    let Some(rest) = fname.strip_prefix("temp") else {
                        continue;
                    };
                    let Some(idx_s) = rest.split('_').next() else {
                        continue;
                    };
                    let Ok(idx) = idx_s.parse::<usize>() else {
                        continue;
                    };
                    let path = f.path();
                    let path = path.to_str().unwrap_or_default();
                    if rest.ends_with("_input") {
                        let Some(v) = read_f64(path) else { continue };
                        let v = v / 1000.0; // millidegrees -> degrees
                        match fs::read_to_string(base.join(format!("temp{idx}_label"))) {
                            Ok(l) => labeled.push((idx, l.trim().to_string(), v)),
                            Err(_) => unlabeled.push((idx, v)),
                        }
                    } else if rest.ends_with("_crit") || rest.ends_with("_max") {
                        if let Some(v) = read_f64(path) {
                            crits.push(v / 1000.0);
                        }
                    }
                }
            }

            let mut anon_pkg = 0usize;
            for (_, label, v) in labeled {
                if let Some(cpu) = parse_core_label(&label) {
                    s.core.entry(cpu).or_insert(v);
                } else if let Some(p) = parse_pkg_label(&label, &mut anon_pkg) {
                    s.pkg.entry(p).or_insert(v);
                }
            }

            // coretemp without labels: temp1 = package, temp2.. = core 0..
            if s.core.is_empty()
                && s.pkg.is_empty()
                && !unlabeled.is_empty()
                && name.contains("coretemp")
            {
                for (idx, v) in unlabeled {
                    if idx == 1 {
                        s.pkg.entry(0).or_insert(v);
                    } else if idx >= 2 {
                        s.core.entry(idx - 2).or_insert(v);
                    }
                }
            }
        }
    }

    // Thermal zones: fallback source and critical trip points.
    if let Ok(dir) = fs::read_dir("/sys/class/thermal") {
        let mut anon_zone = 0usize;
        for zone in dir.flatten() {
            let base = zone.path();
            let ztype = fs::read_to_string(base.join("type")).unwrap_or_default();
            let ztype = ztype.trim().to_lowercase();
            if ztype.contains("pkg")
                || ztype.contains("cpu")
                || ztype.contains("k10")
                || ztype.contains("zen")
                || ztype.contains("x86")
            {
                if let Some(v) = read_f64(base.join("temp").to_str().unwrap_or_default()) {
                    let v = v / 1000.0;
                    if ztype.contains("pkg") {
                        s.pkg.entry(0).or_insert(v);
                    } else {
                        let i = anon_zone;
                        anon_zone += 1;
                        s.pkg.entry(i).or_insert(v);
                    }
                }
            }
            if let Ok(files) = fs::read_dir(&base) {
                for f in files.flatten() {
                    let fname = f.file_name().to_string_lossy().into_owned();
                    let Some(rest) = fname.strip_prefix("trip_point_") else {
                        continue;
                    };
                    let Some(idx_s) = rest.strip_suffix("_temp") else {
                        continue;
                    };
                    let ttype = fs::read_to_string(base.join(format!("trip_point_{idx_s}_type")))
                        .unwrap_or_default();
                    if ttype.trim() == "critical" {
                        if let Some(v) = read_f64(f.path().to_str().unwrap_or_default()) {
                            crits.push(v / 1000.0);
                        }
                    }
                }
            }
        }
    }

    s.max = crits
        .into_iter()
        .filter(|&c| (50.0..=140.0).contains(&c))
        .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s
}

// ------------------------------------------------------------ burners ------

// All burner loops keep their values positive and bounded so they can never
// hit NaN, infinities or denormals: full-rate execution regardless of input.

#[inline(never)]
fn burn_scalar(iters: u64) -> f64 {
    let mut a0 = 1.000_000_1f64;
    let mut a1 = 1.000_000_2f64;
    let mut a2 = 0.999_999_9f64;
    let mut a3 = 1.000_000_3f64;
    let mut a4 = 0.999_999_8f64;
    let mut a5 = 1.000_000_4f64;
    let mut a6 = 0.999_999_7f64;
    let mut a7 = 1.000_000_5f64;
    for _ in 0..iters {
        a0 = a0.mul_add(a1, a2);
        a1 = a1.mul_add(a0, a3);
        a2 = a2.mul_add(a1, a4);
        a3 = a3.mul_add(a2, a5);
        a4 = a4.mul_add(a3, a6);
        a5 = a5.mul_add(a4, a7);
        a6 = a6.mul_add(a5, a0);
        a7 = a7.mul_add(a6, a1);
    }
    std::hint::black_box(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7)
}

// Integer ALUs + L1/L2 cache traffic.
#[inline(never)]
fn burn_int_mem(rounds: u64) {
    let mut buf = [0u64; 4096]; // 32 KiB: fits the per-core L1
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..rounds {
        for slot in buf.iter_mut() {
            x = x
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E_F767_814F);
            *slot = slot.wrapping_add(x) ^ x.rotate_left(13);
        }
    }
    std::hint::black_box(&buf);
    std::hint::black_box(x);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn burn_avx512(iters: u64) -> f64 {
        let mut a = _mm512_set1_pd(1.000_000_1);
        let mut b = _mm512_set1_pd(1.000_000_2);
        let mut c = _mm512_set1_pd(0.999_999_9);
        let mut d = _mm512_set1_pd(1.000_000_3);
        let mut e = _mm512_set1_pd(0.999_999_8);
        let mut f = _mm512_set1_pd(1.000_000_4);
        let mut g = _mm512_set1_pd(0.999_999_7);
        let mut h = _mm512_set1_pd(1.000_000_5);
        for _ in 0..iters {
            a = _mm512_fmadd_pd(a, b, c);
            b = _mm512_fmadd_pd(b, a, d);
            c = _mm512_fmadd_pd(c, d, a);
            d = _mm512_fmadd_pd(d, e, b);
            e = _mm512_fmadd_pd(e, f, c);
            f = _mm512_fmadd_pd(f, g, d);
            g = _mm512_fmadd_pd(g, h, e);
            h = _mm512_fmadd_pd(h, a, f);
        }
        let ab = _mm512_add_pd(a, b);
        let cd = _mm512_add_pd(c, d);
        let ef = _mm512_add_pd(e, f);
        let gh = _mm512_add_pd(g, h);
        _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(ab, cd), _mm512_add_pd(ef, gh)))
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn burn_avx2(iters: u64) -> f64 {
        let mut a = _mm256_set1_pd(1.000_000_1);
        let mut b = _mm256_set1_pd(1.000_000_2);
        let mut c = _mm256_set1_pd(0.999_999_9);
        let mut d = _mm256_set1_pd(1.000_000_3);
        let mut e = _mm256_set1_pd(0.999_999_8);
        let mut f = _mm256_set1_pd(1.000_000_4);
        let mut g = _mm256_set1_pd(0.999_999_7);
        let mut h = _mm256_set1_pd(1.000_000_5);
        for _ in 0..iters {
            a = _mm256_fmadd_pd(a, b, c);
            b = _mm256_fmadd_pd(b, a, d);
            c = _mm256_fmadd_pd(c, d, a);
            d = _mm256_fmadd_pd(d, e, b);
            e = _mm256_fmadd_pd(e, f, c);
            f = _mm256_fmadd_pd(f, g, d);
            g = _mm256_fmadd_pd(g, h, e);
            h = _mm256_fmadd_pd(h, a, f);
        }
        let ab = _mm256_add_pd(a, b);
        let cd = _mm256_add_pd(c, d);
        let ef = _mm256_add_pd(e, f);
        let gh = _mm256_add_pd(g, h);
        let lo = _mm256_castpd256_pd128(_mm256_add_pd(_mm256_add_pd(ab, cd), _mm256_add_pd(ef, gh)));
        let hi = _mm256_extractf128_pd::<1>(_mm256_add_pd(_mm256_add_pd(ab, cd), _mm256_add_pd(ef, gh)));
        _mm_cvtsd_f64(_mm_add_pd(lo, hi))
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum Kernel {
    Avx512,
    Avx2,
    Scalar,
}

#[cfg(target_arch = "x86_64")]
fn pick_kernel() -> Kernel {
    if std::arch::is_x86_feature_detected!("avx512f") {
        Kernel::Avx512
    } else if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        Kernel::Avx2
    } else {
        Kernel::Scalar
    }
}

#[cfg(target_arch = "x86_64")]
fn run_kernel(k: Kernel) {
    match k {
        Kernel::Avx512 => {
            std::hint::black_box(unsafe { x86::burn_avx512(3_000_000) });
        }
        Kernel::Avx2 => {
            std::hint::black_box(unsafe { x86::burn_avx2(4_000_000) });
        }
        Kernel::Scalar => {
            std::hint::black_box(burn_scalar(4_000_000));
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn run_kernel() {
    std::hint::black_box(burn_scalar(4_000_000));
}

#[cfg(target_arch = "x86_64")]
fn kernel_from_arg(s: Option<&str>) -> Kernel {
    match s {
        Some("avx512") => Kernel::Avx512,
        Some("avx2") => Kernel::Avx2,
        Some("scalar") => Kernel::Scalar,
        _ => pick_kernel(),
    }
}

#[cfg(target_arch = "x86_64")]
fn kernel_label(k: Kernel) -> &'static str {
    match k {
        Kernel::Avx512 => "avx512",
        Kernel::Avx2 => "avx2",
        Kernel::Scalar => "scalar",
    }
}

fn worker(cpu: usize, running: Arc<AtomicBool>, isa: Option<String>) {
    if !pin_to_cpu(cpu) {
        eprintln!("moosacpu: warning: could not pin worker to CPU {cpu}");
    }
    #[cfg(target_arch = "x86_64")]
    let kernel = kernel_from_arg(isa.as_deref());
    #[cfg(not(target_arch = "x86_64"))]
    let _ = &isa;
    loop {
        while running.load(Ordering::Relaxed) {
            #[cfg(target_arch = "x86_64")]
            run_kernel(kernel);
            #[cfg(not(target_arch = "x86_64"))]
            run_kernel();
            burn_int_mem(128);
        }
        thread::park();
    }
}

// ------------------------------------------------------------- display -----

const CELL_W: usize = 14;

const RESET: &str = "\x1b[0m";
const RED: &str = "\x1b[31m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const CYAN: &str = "\x1b[36m";
const DIM: &str = "\x1b[2m";
const BOLD: &str = "\x1b[1m";

struct Cell {
    cpu: usize,
    online: bool,
    is_display: bool,
    speed: Option<f64>,
    max_speed: Option<f64>,
    temp: Option<f64>,
    trend: char,
}

fn temp_color(t: f64, tmax: f64) -> &'static str {
    let frac = t / tmax;
    if frac >= 0.85 {
        RED
    } else if frac >= 0.65 {
        YELLOW
    } else {
        GREEN
    }
}

fn visible_len(s: &str) -> usize {
    let b = s.as_bytes();
    let mut n = 0;
    let mut i = 0;
    while i < b.len() {
        if b[i] == 0x1b && i + 1 < b.len() && b[i + 1] == b'[' {
            i += 2;
            while i < b.len() && !(0x40..=0x7e).contains(&b[i]) {
                i += 1;
            }
            i += 1; // skip the final byte of the escape
        } else {
            n += 1;
            i += utf8_width(b[i]);
        }
    }
    n
}

fn utf8_width(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

fn pad_to(s: &str, width: usize) -> String {
    let mut out = s.to_string();
    let v = visible_len(s);
    if v < width {
        out.push_str(&" ".repeat(width - v));
    }
    out
}

fn cell_lines(cell: &Cell, tmax: Option<f64>) -> (String, String) {
    let mut l1 = format!(
        "{BOLD}CPU{:>2}{}{RESET} ",
        cell.cpu,
        if cell.is_display { "*" } else { " " }
    );
    let l2 = if !cell.online {
        l1.push_str(&format!("{DIM} off{RESET}"));
        format!("{DIM} ---{RESET}")
    } else {
        match (cell.speed, cell.max_speed) {
            (Some(s), Some(m)) if s < m * 0.97 => l1.push_str(&format!("{RED}{s:.1}GHz{RESET}")),
            (Some(s), _) => l1.push_str(&format!("{s:.1}GHz")),
            _ => l1.push_str(&format!("{DIM} --{RESET}")),
        }
        match cell.temp {
            Some(t) => {
                let c = temp_color(t, tmax.unwrap_or(100.0));
                let tr = match cell.trend {
                    '+' => format!("{RED}+{RESET}"),
                    '-' => format!("{CYAN}-{RESET}"),
                    '=' => format!("{DIM}={RESET}"),
                    _ => format!("{DIM}?{RESET}"),
                };
                format!("{c}{t:>3.0}°C{RESET} {tr}")
            }
            None => format!("{DIM}  --°C{RESET}"),
        }
    };
    (l1, l2)
}

fn term_width() -> usize {
    let mut ws = Winsize {
        ws_row: 0,
        ws_col: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    if unsafe { ioctl(1, TIOCGWINSZ, &mut ws as *mut Winsize) } == 0 && ws.ws_col > 0 {
        ws.ws_col as usize
    } else {
        std::env::var("COLUMNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(80)
    }
}

fn render(
    out: &mut impl Write,
    cells: &[Cell],
    running: bool,
    burning: usize,
    dcpu: usize,
    tmax: Option<f64>,
    isa: &str,
) {
    let width = term_width();
    let ncols = (width / CELL_W).clamp(1, 8);
    let nrows = cells.len().div_ceil(ncols);

    let tmax_s = match tmax {
        Some(t) => format!("tmax:{t:.0}°C"),
        None => format!("{DIM}tmax:n/a (no CPU temp sensors){RESET}"),
    };

    let mut s = String::new();
    s.push_str("\x1b[H");
    s.push_str(&format!(
        "{BOLD}moosacpu{RESET}   cpus:{}   load:{}{RESET}   burning:{}   display on CPU{}*   isa:{isa}   {tmax_s}\n",
        cells.len(),
        if running {
            format!("{RED}ON")
        } else {
            format!("{GREEN}off")
        },
        burning,
        dcpu,
    ));
    s.push_str(&format!(
        "{DIM}space: start/stop  q: quit     temp: {GREEN}cool{RESET}{DIM} / {YELLOW}warm{RESET}{DIM} / {RED}hot{RESET}{DIM} (vs tmax)     trend: + heating, - cooling, = steady     red speed: below max     *: display cpu{RESET}\n"
    ));
    for r in 0..nrows {
        let mut line1 = String::new();
        let mut line2 = String::new();
        for c in 0..ncols {
            let idx = r * ncols + c;
            if idx < cells.len() {
                let (l1, l2) = cell_lines(&cells[idx], tmax);
                line1.push_str(&pad_to(&l1, CELL_W));
                line2.push_str(&pad_to(&l2, CELL_W));
            } else {
                line1.push_str(&" ".repeat(CELL_W));
                line2.push_str(&" ".repeat(CELL_W));
            }
        }
        s.push_str(&line1);
        s.push('\n');
        s.push_str(&line2);
        s.push('\n');
    }
    s.push_str("\x1b[J");
    let _ = out.write_all(s.as_bytes());
}

// ------------------------------------------------------------ terminal -----

fn enable_raw_mode() -> Option<Termios> {
    let mut t = Termios {
        c_iflag: 0,
        c_oflag: 0,
        c_cflag: 0,
        c_lflag: 0,
        c_line: 0,
        c_cc: [0; 32],
        c_ispeed: 0,
        c_ospeed: 0,
    };
    if unsafe { tcgetattr(0, &mut t) } != 0 {
        return None; // stdin is not a terminal; keep going without raw mode
    }
    let mut raw = t;
    raw.c_lflag &= !(ICANON | ECHO | ISIG);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    unsafe {
        tcsetattr(0, TCSANOW, &raw);
    }
    Some(t)
}

fn restore_terminal(orig: Option<Termios>) {
    if let Some(t) = orig {
        unsafe {
            tcsetattr(0, TCSANOW, &t);
        }
    }
}

// ------------------------------------------------------------- options -----

struct Args {
    display_cpu: Option<usize>,
    isa: Option<String>, // forced burner instruction set: avx512 | avx2 | scalar
}

fn print_help() {
    println!(
        "moosacpu - CPU heat load-tester with a top-like per-CPU display

usage: moosacpu [options]

options:
  --cpu N    run the display on CPU N (default: highest-numbered CPU).
             N must not be 0 on systems with more than one CPU, so that
             CPU 0 always stays part of the load test.
  --isa K    burner instruction set: avx512, avx2 or scalar
             (default: avx512 if the CPU supports it, then avx2, then
             scalar). Useful to compare clock behaviour: on Skylake-SP
             and similar, AVX-512 code legitimately runs below the
             processor base frequency.
  -h, --help show this help

keys:
  space      start / stop the load test (the load is off at startup)
  q, Ctrl-C  quit"
    );
}

fn parse_args() -> Args {
    let mut display_cpu: Option<usize> = None;
    let mut isa: Option<String> = None;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cpu" | "-c" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) => display_cpu = Some(n),
                    None => {
                        eprintln!("moosacpu: --cpu needs a CPU number");
                        std::process::exit(2);
                    }
                }
            }
            "--isa" => {
                i += 1;
                match args.get(i).map(|v| v.to_lowercase()) {
                    Some(s) if matches!(s.as_str(), "avx512" | "avx2" | "scalar") => isa = Some(s),
                    _ => {
                        eprintln!("moosacpu: --isa must be avx512, avx2 or scalar");
                        std::process::exit(2);
                    }
                }
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            other => {
                eprintln!("moosacpu: unknown argument '{other}'\n");
                print_help();
                std::process::exit(2);
            }
        }
        i += 1;
    }
    Args { display_cpu, isa }
}

fn resolve_display_cpu(arg: Option<usize>, cpus: &[usize]) -> usize {
    if let Some(c) = arg {
        if c == 0 && cpus.len() > 1 {
            eprintln!("moosacpu: the display CPU must not be CPU 0 on multi-CPU systems");
            std::process::exit(1);
        }
        if !cpus.contains(&c) {
            eprintln!("moosacpu: CPU {c} is not present (present CPUs: {cpus:?})");
            std::process::exit(1);
        }
        return c;
    }
    // Default: the highest-numbered online CPU that is not 0.
    for &c in cpus.iter().rev() {
        if c != 0 && cpu_online(c) {
            return c;
        }
    }
    cpus[cpus.len() - 1]
}

fn toggle(running: &AtomicBool, workers: &[thread::JoinHandle<()>]) {
    let now_on = !running.load(Ordering::Relaxed);
    running.store(now_on, Ordering::Relaxed);
    if now_on {
        for w in workers {
            w.thread().unpark();
        }
    }
}

// ----------------------------------------------------------------- main -----

fn main() {
    let args = parse_args();

    let cpus = discover_cpus();
    if cpus.is_empty() {
        eprintln!("moosacpu: no CPUs found under /sys/devices/system/cpu");
        std::process::exit(1);
    }
    let dcpu = resolve_display_cpu(args.display_cpu, &cpus);

    // Ctrl-C is handled via the key loop, but catch SIGINT/SIGTERM from
    // outside as well so the terminal is restored.
    unsafe {
        signal(SIGINT, on_signal as extern "C" fn(CInt) as usize);
        signal(SIGTERM, on_signal as extern "C" fn(CInt) as usize);
    }

    let orig_termios = enable_raw_mode();

    if !pin_to_cpu(dcpu) {
        eprintln!("moosacpu: warning: could not pin display thread to CPU {dcpu}");
    }

    // The load test only starts once space is pressed.
    let running = Arc::new(AtomicBool::new(false));

    // Burner ISA: forced via --isa, otherwise the best the CPU supports.
    #[cfg(target_arch = "x86_64")]
    let isa_label: &str = match args.isa.as_deref() {
        Some(s) => s,
        None => kernel_label(kernel_from_arg(None)),
    };
    #[cfg(not(target_arch = "x86_64"))]
    let isa_label: &str = match args.isa.as_deref() {
        None | Some("scalar") => "scalar",
        Some(other) => {
            eprintln!("moosacpu: --isa {other} is not supported on this architecture");
            std::process::exit(2);
        }
    };

    let mut workers: Vec<thread::JoinHandle<()>> = Vec::new();
    for &cpu in &cpus {
        if cpu == dcpu || !cpu_online(cpu) {
            continue;
        }
        let r = Arc::clone(&running);
        let isa = args.isa.clone();
        let h = thread::Builder::new()
            .name(format!("moosacpu-burn-{cpu}"))
            .spawn(move || worker(cpu, r, isa))
            .expect("failed to spawn worker thread");
        workers.push(h);
    }
    let burning = workers.len();

    let mut sensors: Sensors;
    let mut prev_temp: HashMap<usize, f64> = HashMap::new();
    let mut peak_temp: HashMap<usize, f64> = HashMap::new();
    let mut pollfd = PollFd {
        fd: 0,
        events: POLLIN,
        revents: 0,
    };

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let _ = write!(out, "\x1b[?25l\x1b[2J");

    loop {
        // One-second refresh is paced by the poll timeout.
        let pr = unsafe { poll(&mut pollfd, 1, 1000) };
        // POLLHUP/POLLERR (without POLLIN) means stdin went away (pipe EOF):
        // read() would return 0 or -1, so treat it the same.
        if pr > 0 && (pollfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0 {
            let mut buf = [0u8; 64];
            let n = unsafe { read(0, buf.as_mut_ptr() as *mut std::ffi::c_void, buf.len()) };
            if n <= 0 {
                break; // EOF on stdin
            }
            let mut quit = false;
            for &k in &buf[..n as usize] {
                match k {
                    b' ' => toggle(&running, &workers),
                    b'q' | b'Q' | 0x03 => quit = true,
                    _ => {}
                }
            }
            if quit {
                break;
            }
        }
        if QUIT.load(Ordering::Relaxed) {
            break;
        }

        sensors = collect_sensors();
        let tmax = sensors.tmax();

        let mut cells: Vec<Cell> = Vec::with_capacity(cpus.len());
        let cpuinfo = read_cpuinfo();
        for &cpu in &cpus {
            let online = cpu_online(cpu);
            let base = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq");
            let speed = read_f64(&format!("{base}/scaling_cur_freq"))
                .or_else(|| read_f64(&format!("{base}/cpuinfo_cur_freq")))
                .map(|khz| khz / 1_000_000.0)
                .or_else(|| cpuinfo.ghz.get(&cpu).copied());
            let max_speed = read_f64(&format!("{base}/cpuinfo_max_freq"))
                .or_else(|| read_f64(&format!("{base}/scaling_max_freq")))
                .map(|khz| khz / 1_000_000.0);
            let temp = sensors.temp_of(cpu, cpuinfo.pkg.get(&cpu).copied());
            let trend = match (prev_temp.get(&cpu), temp) {
                (Some(&p), Some(t)) if t > p + 0.5 => '+',
                (Some(&p), Some(t)) if t < p - 0.5 => '-',
                (Some(_), Some(_)) => '=',
                _ => '?',
            };
            if let Some(t) = temp {
                prev_temp.insert(cpu, t);
                match peak_temp.get(&cpu) {
                    Some(&p) if t <= p => {}
                    _ => {
                        peak_temp.insert(cpu, t);
                    }
                }
            }
            cells.push(Cell {
                cpu,
                online,
                is_display: cpu == dcpu,
                speed,
                max_speed,
                temp,
                trend,
            });
        }

        render(
            &mut out,
            &cells,
            running.load(Ordering::Relaxed),
            burning,
            dcpu,
            tmax,
            isa_label,
        );
        let _ = out.flush();
    }

    let _ = writeln!(out, "\x1b[?25h\x1b[J");
    let _ = out.flush();
    restore_terminal(orig_termios);

    if !peak_temp.is_empty() {
        let mut peaks: Vec<(usize, f64)> = peak_temp.into_iter().collect();
        peaks.sort_unstable_by_key(|&(c, _)| c);
        print!("peak temperatures:  ");
        let mut first = true;
        for (c, t) in peaks {
            if !first {
                print!("   ");
            }
            first = false;
            print!("cpu{c}={t:.0}°C");
        }
        println!();
    }
}
