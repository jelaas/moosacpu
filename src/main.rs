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
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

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
    fn geteuid() -> u32;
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
// still reports "cpu MHz" and "physical id" per processor. "cpu MHz" is
// used as a fallback so the grid shows a speed instead of "--" (note: it
// reports the *current* frequency, which is static in a guest). The
// "physical id" maps package-level temperatures (e.g. IPMI "CPU1 Temp")
// to the CPUs of the right socket. The "model name" line ("... @ 2.60GHz")
// carries the guaranteed base clock, used when cpufreq exposes no
// base_frequency.
struct Cpuinfo {
    ghz: HashMap<usize, f64>,     // cpu -> current GHz (from "cpu MHz")
    pkg: HashMap<usize, usize>,   // cpu -> package index (from "physical id")
    nominal: HashMap<usize, f64>, // cpu -> base GHz (from "model name @ X GHz")
}

fn parse_model_name_ghz(model: &str) -> Option<f64> {
    let at = model.find('@')?;
    let rest = model[at + 1..].trim();
    let digits: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    digits.parse().ok()
}

fn read_cpuinfo() -> Cpuinfo {
    let mut info = Cpuinfo {
        ghz: HashMap::new(),
        pkg: HashMap::new(),
        nominal: HashMap::new(),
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
        } else if let Some(rest) = line.strip_prefix("model name") {
            let name = rest.split(':').nth(1).unwrap_or_default();
            if let (Some(cpu), Some(ghz)) = (current, parse_model_name_ghz(name)) {
                info.nominal.insert(cpu, ghz);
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

// Burner ISA levels, shared with the workers through an AtomicU8:
// 0 = scalar, 1 = avx2, 2 = avx512. 'i' cycles through the supported ones.
#[cfg(target_arch = "x86_64")]
fn max_isa_level() -> u8 {
    if std::arch::is_x86_feature_detected!("avx512f") {
        2
    } else if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        1
    } else {
        0
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn max_isa_level() -> u8 {
    0
}

#[cfg(target_arch = "x86_64")]
fn kernel_from_level(level: u8) -> Kernel {
    match level {
        2 => Kernel::Avx512,
        1 => Kernel::Avx2,
        _ => Kernel::Scalar,
    }
}

#[cfg(target_arch = "x86_64")]
fn isa_label_for_level(level: u8) -> &'static str {
    match level {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn isa_label_for_level(_level: u8) -> &'static str {
    "scalar"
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

fn worker(cpu: usize, running: Arc<AtomicBool>, isa_level: Arc<AtomicU8>) {
    if !pin_to_cpu(cpu) {
        eprintln!("moosacpu: warning: could not pin worker to CPU {cpu}");
    }
    loop {
        while running.load(Ordering::Relaxed) {
            // The ISA level can be switched from the display at any time.
            #[cfg(target_arch = "x86_64")]
            run_kernel(kernel_from_level(isa_level.load(Ordering::Relaxed)));
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = &isa_level;
                run_kernel();
            }
            burn_int_mem(128);
        }
        thread::park();
    }
}

// ---------------------------------------------------- power & throttling ----

// Per-CPU throttle state in the last sample.
#[derive(Clone, Copy, Default)]
struct ThrottleInfo {
    thermal: bool,
    power: bool,
    current: bool,
    cross: bool,
    events: bool, // sysfs event counters ticked (fallback when no MSR access)
}

#[derive(Clone, Copy, PartialEq)]
enum ThrottleMode {
    Msr,      // live status from IA32_THERM_STATUS
    Counters, // event deltas from thermal_throttle sysfs counters
}

struct Rapl {
    last_uj: f64,
    max_uj: f64,
}

struct PwrState {
    last_tick: Instant,
    rapl: HashMap<usize, Rapl>,
    counters: HashMap<usize, [u64; 4]>,
}

impl PwrState {
    fn new() -> Self {
        Self {
            last_tick: Instant::now(),
            rapl: HashMap::new(),
            counters: HashMap::new(),
        }
    }
}

fn read_u64(path: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

// Read a model-specific register straight from /dev/cpu/N/msr. Needs the
// `msr` kernel module (see ensure_msr_module below); falls back to sysfs
// counters otherwise.
fn read_msr(cpu: usize, addr: u64) -> Option<u64> {
    use std::os::unix::fs::FileExt;
    let f = fs::File::open(format!("/dev/cpu/{cpu}/msr")).ok()?;
    let mut buf = [0u8; 8];
    f.read_at(&mut buf, addr).ok()?;
    Some(u64::from_le_bytes(buf))
}

// Live thermal/power throttle status of one core from IA32_THERM_STATUS.
fn read_msr_thermal(cpu: usize) -> Option<u64> {
    read_msr(cpu, 0x19C)
}

// All-core turbo ceilings per instruction set, from the turbo ratio limit
// MSRs. Bits 63:56 of each MSR hold the ratio for 8-or-more active cores
// (i.e. the all-core ceiling on 14-core Xeons), in units of 100 MHz.
//   IA32_TURBO_RATIO_LIMIT  (0x1AD): non-AVX
//   IA32_TURBO_RATIO_LIMIT1 (0x1AE): AVX2
//   IA32_TURBO_RATIO_LIMIT2 (0x1AF): AVX-512
struct TurboCeilings {
    non_avx: Option<f64>,
    avx2: Option<f64>,
    avx512: Option<f64>,
}

impl TurboCeilings {
    fn for_level(&self, level: u8) -> Option<f64> {
        match level {
            2 => self.avx512,
            1 => self.avx2,
            _ => self.non_avx,
        }
    }
}

fn ratio_of(v: Option<u64>) -> Option<f64> {
    let r = (v? >> 56) & 0xFF;
    if (10..=100).contains(&r) {
        Some(r as f64 / 10.0)
    } else {
        None
    }
}

fn read_turbo_ceilings(cpu: usize) -> Option<TurboCeilings> {
    let non_avx = ratio_of(read_msr(cpu, 0x1AD))?;
    let max_level = max_isa_level();
    let avx2 = if max_level >= 1 {
        ratio_of(read_msr(cpu, 0x1AE))
    } else {
        None
    };
    let avx512 = if max_level >= 2 {
        ratio_of(read_msr(cpu, 0x1AF))
    } else {
        None
    };
    Some(TurboCeilings {
        non_avx: Some(non_avx),
        avx2,
        avx512,
    })
}

// Nominal base clock resolution: the cpufreq base_frequency attribute
// (PLATFORM_INFO MSR via intel_pstate/amd-pstate) first; otherwise the
// guaranteed base clock from the "model name" ("... @ 2.60GHz"); otherwise
// ~70% of the max turbo clock. The fallbacks are only used when real
// cpufreq data exists, so guests (whose reported MHz is static) get no
// colour coding.
fn resolve_base(base_freq: Option<f64>, nominal: Option<f64>, max_speed: Option<f64>) -> Option<f64> {
    base_freq
        .or_else(|| max_speed.and(nominal))
        .or_else(|| max_speed.map(|m| m * 0.7))
}

// "Full tilt" threshold resolution: an explicit --red-above wins; otherwise
// the per-ISA all-core turbo ceiling when the MSR could be read; otherwise
// 90% of the maximum turbo clock.
fn resolve_red_above(
    forced: Option<f64>,
    ceiling: Option<f64>,
    max_speed: Option<f64>,
) -> Option<f64> {
    if forced.is_some() {
        return forced;
    }
    match (ceiling, max_speed) {
        (Some(c), Some(m)) => Some(c.min(m)),
        (Some(c), None) => Some(c),
        (None, Some(m)) => Some(m * 0.9),
        (None, None) => None,
    }
}

// Best-effort attempt to make the `msr` module available, so the live
// per-core throttle status works. Only tried as root; every failure is
// ignored silently (the display then falls back to the sysfs counters).
#[cfg(target_arch = "x86_64")]
fn ensure_msr_module() {
    // Already readable? Nothing to do.
    for cpu in 0..2 {
        if fs::File::open(format!("/dev/cpu/{cpu}/msr")).is_ok() {
            return;
        }
    }
    if unsafe { geteuid() } != 0 {
        return; // modprobe would only fail as a normal user
    }
    for candidate in ["/usr/sbin/modprobe", "/sbin/modprobe", "modprobe"] {
        let ok = std::process::Command::new(candidate)
            .arg("msr")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|st| st.success())
            .unwrap_or(false);
        if ok {
            break;
        }
    }
}

// RAPL package zones: (zone index, PL1 power limit in watts if readable).
fn rapl_zones() -> Vec<(usize, Option<f64>)> {
    let mut zones = Vec::new();
    let Ok(dir) = fs::read_dir("/sys/class/powercap") else {
        return zones;
    };
    for entry in dir.flatten() {
        let fname = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = fname.strip_prefix("intel-rapl:") else {
            continue;
        };
        let Ok(idx) = rest.parse::<usize>() else {
            continue; // skips intel-rapl:N:M sub-zones (e.g. dram)
        };
        let base = entry.path();
        let name = fs::read_to_string(base.join("name")).unwrap_or_default();
        if !name.trim().starts_with("package") {
            continue;
        }
        let limit =
            read_f64(base.join("constraint_0_power_limit_uw").to_str().unwrap_or_default())
                .map(|uw| uw / 1_000_000.0);
        zones.push((idx, limit));
    }
    zones.sort_unstable_by_key(|&(idx, _)| idx);
    zones
}

// Package power draw in watts: delta of the RAPL energy counter over the
// time since the previous sample.
fn sample_power(state: &mut PwrState) -> Vec<(usize, f64, Option<f64>)> {
    let mut out = Vec::new();
    let now = Instant::now();
    let dt = now.duration_since(state.last_tick).as_secs_f64();
    state.last_tick = now;
    if dt < 0.05 {
        return out;
    }
    for (idx, limit) in rapl_zones() {
        let base = format!("/sys/class/powercap/intel-rapl:{idx}");
        let Some(e_new) = read_f64(&format!("{base}/energy_uj")) else {
            continue;
        };
        let max_range = state
            .rapl
            .get(&idx)
            .map(|r| r.max_uj)
            .filter(|&m| m > 0.0)
            .unwrap_or_else(|| {
                read_f64(&format!("{base}/max_energy_range_uj")).unwrap_or(0.0)
            });
        if let Some(prev) = state.rapl.get(&idx) {
            let mut e = e_new;
            if e < prev.last_uj {
                e += prev.max_uj.max(max_range); // counter wrapped around
            }
            if e >= prev.last_uj {
                out.push((idx, (e - prev.last_uj) / 1_000_000.0 / dt, limit));
            }
        }
        state.rapl.insert(
            idx,
            Rapl {
                last_uj: e_new,
                max_uj: max_range,
            },
        );
    }
    out
}

// sysfs per-CPU throttle event counters: (file, kind) where kinds 0..1 are
// thermal reasons and 2..3 are power-limit reasons.
const THROTTLE_COUNTER_FILES: [&str; 4] = [
    "core_throttle_count",
    "package_throttle_count",
    "package_power_limit_count",
    "core_power_limit_count",
];

fn sample_throttle(
    state: &mut PwrState,
    cpus: &[usize],
) -> (HashMap<usize, ThrottleInfo>, Option<ThrottleMode>) {
    let mut out = HashMap::new();

    // Prefer live MSR status when the kernel lets us read it.
    let mut any_msr = false;
    for &cpu in cpus {
        if let Some(v) = read_msr_thermal(cpu) {
            any_msr = true;
            out.insert(
                cpu,
                ThrottleInfo {
                    thermal: v & 0x155 != 0,   // bits 0,2,4,6,8
                    power: v & 0x400 != 0,     // bit 10: power limitation
                    current: v & 0x1000 != 0,  // bit 12: current limitation
                    cross: v & 0x4000 != 0,    // bit 14: cross-domain limit
                    events: false,
                },
            );
        }
    }
    if any_msr {
        return (out, Some(ThrottleMode::Msr));
    }

    // Fallback: deltas of the thermal_throttle counters since last sample.
    for &cpu in cpus {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/thermal_throttle");
        let prev = state.counters.get(&cpu).copied().unwrap_or([0; 4]);
        let mut cur = [0u64; 4];
        let mut any_file = false;
        for (i, file) in THROTTLE_COUNTER_FILES.iter().enumerate() {
            if let Some(v) = read_u64(&format!("{base}/{file}")) {
                any_file = true;
                cur[i] = v;
            }
        }
        if !any_file {
            continue;
        }
        let thermal = cur[0].saturating_sub(prev[0]) + cur[1].saturating_sub(prev[1]);
        let power = cur[2].saturating_sub(prev[2]) + cur[3].saturating_sub(prev[3]);
        state.counters.insert(cpu, cur);
        out.insert(
            cpu,
            ThrottleInfo {
                thermal: thermal > 0,
                power: power > 0,
                current: false,
                cross: false,
                events: thermal + power > 0,
            },
        );
    }
    let mode = if out.is_empty() {
        None
    } else {
        Some(ThrottleMode::Counters)
    };
    (out, mode)
}

// One-line summary for the display: per-package power (vs. PL1 limit) and
// aggregate throttle reasons. Always returns a line so the layout stays
// stable; "power: n/a" when there is no RAPL data.
fn build_status(
    power: &[(usize, f64, Option<f64>)],
    codes: &HashMap<usize, ThrottleInfo>,
    mode: Option<ThrottleMode>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if power.is_empty() {
        parts.push("power: n/a".to_string());
    } else {
        let pkgs: Vec<String> = power
            .iter()
            .map(|(idx, w, limit)| match limit {
                Some(l) if *w >= l * 0.98 => format!("{RED}pkg{idx} {w:.0}W/{l:.0}W{RESET}"),
                Some(l) => format!("pkg{idx} {w:.0}W/{l:.0}W"),
                None => format!("pkg{idx} {w:.0}W"),
            })
            .collect();
        parts.push(format!("power: {}", pkgs.join("  ")));
    }
    match mode {
        Some(ThrottleMode::Msr) => {
            let (mut t, mut p, mut i, mut x) = (0usize, 0usize, 0usize, 0usize);
            for c in codes.values() {
                t += c.thermal as usize;
                p += c.power as usize;
                i += c.current as usize;
                x += c.cross as usize;
            }
            if t + p + i + x > 0 {
                parts.push(format!(
                    "throttling: {RED}T×{t}{RESET} {YELLOW}P×{p} I×{i} X×{x}{RESET}"
                ));
            }
        }
        Some(ThrottleMode::Counters) => {
            let (mut t, mut p) = (0usize, 0usize);
            for c in codes.values() {
                t += c.thermal as usize;
                p += c.power as usize;
            }
            if t + p > 0 {
                parts.push(format!(
                    "{YELLOW}throttle events: thermal×{t}  power×{p}{RESET}"
                ));
            }
        }
        None => {}
    }
    format!("{DIM}{}{RESET}", parts.join("    "))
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
    base_speed: Option<f64>, // nominal (guaranteed) base clock, GHz
    red_above: Option<f64>,  // speeds at/above this GHz are red
    temp: Option<f64>,
    trend: char,
    throttle: ThrottleInfo,
}

// Speed colour scheme (inverted from the old "below max = red"):
//   green  below the nominal base clock (idle, or throttled below base —
//          throttle codes T/P/I/X tell why)
//   yellow at/above base (boost active)
//   red    at/above the "full tilt" threshold (near max turbo)
// No colour when the thresholds are unknown (e.g. a domU with no cpufreq).
fn speed_color(speed: f64, base: Option<f64>, red_above: Option<f64>) -> Option<&'static str> {
    match (base, red_above) {
        (_, Some(r)) if speed >= r => Some(RED),
        (Some(b), _) if speed >= b => Some(YELLOW),
        (Some(_), _) => Some(GREEN),
        _ => None,
    }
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
        match cell.speed {
            Some(s) => match speed_color(s, cell.base_speed, cell.red_above) {
                Some(c) => l1.push_str(&format!("{c}{s:.1}GHz{RESET}")),
                None => l1.push_str(&format!("{s:.1}GHz")),
            },
            None => l1.push_str(&format!("{DIM} --{RESET}")),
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
                // Throttle reason codes: T thermal, P power, I current,
                // X cross-domain (MSR), or ! when the sysfs event counters
                // ticked and no MSR status is available.
                let mut codes = String::new();
                if cell.throttle.thermal {
                    codes.push_str(&format!("{RED}T{RESET}"));
                }
                if cell.throttle.power {
                    codes.push_str(&format!("{YELLOW}P{RESET}"));
                }
                if cell.throttle.current {
                    codes.push_str(&format!("{YELLOW}I{RESET}"));
                }
                if cell.throttle.cross {
                    codes.push_str(&format!("{YELLOW}X{RESET}"));
                }
                if codes.is_empty() && cell.throttle.events {
                    codes.push_str(&format!("{YELLOW}!{RESET}"));
                }
                format!("{c}{t:>3.0}°C{RESET} {tr}{codes}")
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

struct UiState<'a> {
    running: bool,
    burning: usize,
    dcpu: usize,
    tmax: Option<f64>,
    isa: &'a str,
    tilt: &'a str,   // "tilt:2.9G" or "tilt:auto"
    status: &'a str,
}

fn render(out: &mut impl Write, cells: &[Cell], ui: &UiState) {
    let width = term_width();
    let ncols = (width / CELL_W).clamp(1, 8);
    let nrows = cells.len().div_ceil(ncols);

    let tmax_s = match ui.tmax {
        Some(t) => format!("tmax:{t:.0}°C"),
        None => format!("{DIM}tmax:n/a (no CPU temp sensors){RESET}"),
    };

    let mut s = String::new();
    s.push_str("\x1b[H");
    s.push_str(&format!(
        "{BOLD}moosacpu{RESET}   cpus:{}   load:{}{RESET}   burning:{}   display on CPU{}*   isa:{}   {}   {tmax_s}\x1b[K\n",
        cells.len(),
        if ui.running {
            format!("{RED}ON")
        } else {
            format!("{GREEN}off")
        },
        ui.burning,
        ui.dcpu,
        ui.isa,
        ui.tilt,
    ));
    s.push_str(&format!(
        "{DIM}space: start/stop  q: quit  i: switch isa     temp: {GREEN}cool{RESET}{DIM} / {YELLOW}warm{RESET}{DIM} / {RED}hot{RESET}{DIM} (vs tmax)     trend: + heating, - cooling, = steady     speed: {GREEN}below base{RESET}{DIM}, {YELLOW}at/above base{RESET}{DIM}, {RED}full tilt{RESET}{DIM}     *: display cpu     throttle: T thermal, P power, I current, X cross, ! events{RESET}\x1b[K\n"
    ));
    // The status line is always shown (power: n/a when there is no data)
    // so the layout never shifts between frames.
    s.push_str(ui.status);
    s.push_str("\x1b[K\n");
    for r in 0..nrows {
        let mut line1 = String::new();
        let mut line2 = String::new();
        for c in 0..ncols {
            let idx = r * ncols + c;
            if idx < cells.len() {
                let (l1, l2) = cell_lines(&cells[idx], ui.tmax);
                line1.push_str(&pad_to(&l1, CELL_W));
                line2.push_str(&pad_to(&l2, CELL_W));
            } else {
                line1.push_str(&" ".repeat(CELL_W));
                line2.push_str(&" ".repeat(CELL_W));
            }
        }
        s.push_str(&line1);
        s.push_str("\x1b[K\n");
        s.push_str(&line2);
        s.push_str("\x1b[K\n");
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
    red_above: Option<f64>, // speeds at/above this GHz are shown red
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
  --red-above G
             show clock speeds at or above G GHz in red
             (default: 90% of the maximum turbo frequency).
             Speeds below the processor base frequency are green,
             between base and this threshold yellow.
  -h, --help show this help

keys:
  space      start / stop the load test (the load is off at startup)
  i          cycle the burner ISA: scalar -> avx2 -> avx512 -> scalar
             (only through ISAs the CPU supports)
  q, Ctrl-C  quit"
    );
}

fn parse_args() -> Args {
    let mut display_cpu: Option<usize> = None;
    let mut isa: Option<String> = None;
    let mut red_above: Option<f64> = None;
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
            "--red-above" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f64>().ok()) {
                    Some(n) if n > 0.0 => red_above = Some(n),
                    _ => {
                        eprintln!("moosacpu: --red-above needs a frequency in GHz");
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
    Args {
        display_cpu,
        isa,
        red_above,
    }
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

    // Live per-core throttle status needs the msr module; load it if we can.
    #[cfg(target_arch = "x86_64")]
    ensure_msr_module();

    if !pin_to_cpu(dcpu) {
        eprintln!("moosacpu: warning: could not pin display thread to CPU {dcpu}");
    }

    // The load test only starts once space is pressed.
    let running = Arc::new(AtomicBool::new(false));

    // Burner ISA level, shared with the workers and switchable at runtime
    // with 'i'. 0 = scalar, 1 = avx2, 2 = avx512.
    #[cfg(target_arch = "x86_64")]
    let max_level = max_isa_level();
    #[cfg(not(target_arch = "x86_64"))]
    let max_level = 0u8;
    #[cfg(not(target_arch = "x86_64"))]
    if let Some(other) = args.isa.as_deref() {
        if other != "scalar" {
            eprintln!("moosacpu: --isa {other} is not supported on this architecture");
            std::process::exit(2);
        }
    }
    let initial_level: u8 = match args.isa.as_deref() {
        Some("avx512") => 2,
        Some("avx2") => 1,
        _ => max_level, // default: the best the CPU supports
    }
    .min(max_level);
    let isa_level = Arc::new(AtomicU8::new(initial_level));

    let mut workers: Vec<thread::JoinHandle<()>> = Vec::new();
    for &cpu in &cpus {
        if cpu == dcpu || !cpu_online(cpu) {
            continue;
        }
        let r = Arc::clone(&running);
        let il = Arc::clone(&isa_level);
        let h = thread::Builder::new()
            .name(format!("moosacpu-burn-{cpu}"))
            .spawn(move || worker(cpu, r, il))
            .expect("failed to spawn worker thread");
        workers.push(h);
    }
    let burning = workers.len();

    let mut sensors: Sensors;
    let mut pwr = PwrState::new();
    let mut ceilings: HashMap<usize, TurboCeilings> = HashMap::new();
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
                    b'i' | b'I' => {
                        // cycle scalar -> avx2 -> avx512 -> scalar
                        let l = isa_level.load(Ordering::Relaxed);
                        isa_level.store((l + 1) % (max_level + 1), Ordering::Relaxed);
                    }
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

        // Power (RAPL) and throttle sampling, once per second.
        let power = sample_power(&mut pwr);
        let (throttle, throttle_mode) = sample_throttle(&mut pwr, &cpus);
        let status = build_status(&power, &throttle, throttle_mode);

        let level = isa_level.load(Ordering::Relaxed);
        // Probe the per-ISA all-core turbo ceilings once per CPU (the MSR
        // only becomes readable after the msr module loads, so retry
        // lazily until it works).
        for &cpu in &cpus {
            // Retry until the msr module becomes readable.
            if let std::collections::hash_map::Entry::Vacant(e) = ceilings.entry(cpu) {
                if let Some(c) = read_turbo_ceilings(cpu) {
                    e.insert(c);
                }
            }
        }
        let tilt_ghz = ceilings
            .values()
            .filter_map(|c| c.for_level(level))
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let tilt_s = match tilt_ghz {
            Some(t) => format!("tilt:{t:.1}G"),
            None => "tilt:auto".to_string(),
        };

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
            // Nominal base clock: cpufreq base_frequency, else the
            // "model name @ X GHz" base, else ~70% of max.
            let base_speed = resolve_base(
                read_f64(&format!("{base}/base_frequency")).map(|khz| khz / 1_000_000.0),
                cpuinfo.nominal.get(&cpu).copied(),
                max_speed,
            );
            // "Full tilt": --red-above, else the per-ISA all-core turbo
            // ceiling from the turbo ratio MSRs, else 90% of max turbo.
            let red_above = resolve_red_above(
                args.red_above,
                ceilings.get(&cpu).and_then(|c| c.for_level(level)),
                max_speed,
            );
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
                base_speed,
                red_above,
                temp,
                trend,
                throttle: throttle.get(&cpu).copied().unwrap_or_default(),
            });
        }

        let ui = UiState {
            running: running.load(Ordering::Relaxed),
            burning,
            dcpu,
            tmax,
            isa: isa_label_for_level(level),
            tilt: &tilt_s,
            status: &status,
        };
        render(&mut out, &cells, &ui);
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

// ------------------------------------------------------------------ tests ---

#[cfg(test)]
mod tests {
    use super::*;

    fn strip_ansi(s: &str) -> String {
        let mut out = String::new();
        let b = s.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if b[i] == 0x1b && i + 1 < b.len() && b[i + 1] == b'[' {
                i += 2;
                while i < b.len() && !(0x40..=0x7e).contains(&b[i]) {
                    i += 1;
                }
                i += 1;
            } else {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out
    }

    #[test]
    fn status_power_line() {
        let power = vec![(0, 141.2, Some(145.0)), (1, 138.0, Some(145.0))];
        let s = build_status(&power, &HashMap::new(), None);
        let plain = strip_ansi(&s);
        assert!(plain.contains("power: pkg0 141W/145W  pkg1 138W/145W"), "{plain}");
    }

    #[test]
    fn status_power_at_limit_is_red() {
        let power = vec![(0, 145.0, Some(145.0))];
        let s = build_status(&power, &HashMap::new(), None);
        let plain = strip_ansi(&s);
        assert!(plain.contains("pkg0 145W/145W"), "{plain}");
        assert!(s.contains(RED), "limit colour missing: {s}");
    }

    #[test]
    fn status_msr_throttle() {
        let mut codes = HashMap::new();
        codes.insert(0, ThrottleInfo { thermal: true, ..Default::default() });
        codes.insert(1, ThrottleInfo { power: true, ..Default::default() });
        codes.insert(2, ThrottleInfo { current: true, cross: true, ..Default::default() });
        let s = build_status(&[], &codes, Some(ThrottleMode::Msr));
        let plain = strip_ansi(&s);
        assert!(plain.contains("throttling: T×1 P×1 I×1 X×1"), "{plain}");
    }

    #[test]
    fn status_counters_throttle() {
        let mut codes = HashMap::new();
        codes.insert(3, ThrottleInfo { thermal: true, events: true, ..Default::default() });
        codes.insert(4, ThrottleInfo { power: true, events: true, ..Default::default() });
        let s = build_status(&[], &codes, Some(ThrottleMode::Counters));
        let plain = strip_ansi(&s);
        assert!(plain.contains("throttle events: thermal×1  power×1"), "{plain}");
    }

    #[test]
    fn status_always_shown() {
        // No power data and no throttle info: the line still exists.
        let s = build_status(&[], &HashMap::new(), None);
        let plain = strip_ansi(&s);
        assert!(plain.contains("power: n/a"), "{plain}");
    }

    #[test]
    fn parse_pkg_labels() {
        let mut anon = 0usize;
        assert_eq!(parse_pkg_label("Package id 0", &mut anon), Some(0));
        assert_eq!(parse_pkg_label("Package id 1", &mut anon), Some(1));
        assert_eq!(parse_pkg_label("CPU1 Temp", &mut anon), Some(0));
        assert_eq!(parse_pkg_label("CPU 2 Temp", &mut anon), Some(1));
        assert_eq!(parse_pkg_label("Tctl", &mut anon), Some(0));
        assert_eq!(parse_pkg_label("Tctl", &mut anon), Some(1)); // anon counter advances
        assert_eq!(parse_pkg_label("Core 3", &mut anon), None);
    }

    #[test]
    fn core_labels() {
        assert_eq!(parse_core_label("Core 0"), Some(0));
        assert_eq!(parse_core_label("Core 27"), Some(27));
        assert_eq!(parse_core_label("Package id 0"), None);
        assert_eq!(parse_core_label("CPU1 Temp"), None);
    }

    #[test]
    fn speed_colors() {
        // base 2.6 GHz, red at 3.3 GHz
        assert_eq!(speed_color(1.2, Some(2.6), Some(3.3)), Some(GREEN));
        assert_eq!(speed_color(2.6, Some(2.6), Some(3.3)), Some(YELLOW));
        assert_eq!(speed_color(3.0, Some(2.6), Some(3.3)), Some(YELLOW));
        assert_eq!(speed_color(3.3, Some(2.6), Some(3.3)), Some(RED));
        assert_eq!(speed_color(3.7, Some(2.6), Some(3.3)), Some(RED));
    }

    #[test]
    fn speed_colors_no_thresholds() {
        // Unknown base (e.g. domU with no cpufreq): no colour unless a
        // --red-above threshold is exceeded.
        assert_eq!(speed_color(2.6, None, None), None);
        assert_eq!(speed_color(2.6, None, Some(3.3)), None);
        assert_eq!(speed_color(3.3, None, Some(3.3)), Some(RED));
        assert_eq!(speed_color(3.7, None, Some(3.3)), Some(RED));
    }

    #[test]
    fn turbo_ratio_parsing() {
        // all-core ratio 29 (bits 63:56) -> 2.9 GHz
        assert_eq!(ratio_of(Some(29 << 56)), Some(2.9));
        // ratio 37 -> 3.7 GHz
        assert_eq!(ratio_of(Some(37 << 56)), Some(3.7));
        // out of range (0 or >100) -> None
        assert_eq!(ratio_of(Some(0)), None);
        assert_eq!(ratio_of(Some(0xFF << 56)), None);
        assert_eq!(ratio_of(None), None);
    }

    #[test]
    fn red_above_resolution() {
        // explicit --red-above always wins
        assert_eq!(resolve_red_above(Some(3.3), Some(2.9), Some(3.7)), Some(3.3));
        // per-ISA ceiling preferred over the 90%-of-max fallback
        assert_eq!(resolve_red_above(None, Some(2.9), Some(3.7)), Some(2.9));
        // ceiling is capped at the max turbo clock
        assert_eq!(resolve_red_above(None, Some(4.5), Some(3.7)), Some(3.7));
        // ceiling only
        assert_eq!(resolve_red_above(None, Some(2.9), None), Some(2.9));
        // fallback: 90% of max
        assert_eq!(resolve_red_above(None, None, Some(3.7)), Some(3.33));
        // nothing known
        assert_eq!(resolve_red_above(None, None, None), None);
    }

    #[test]
    fn ceilings_per_level() {
        let c = TurboCeilings {
            non_avx: Some(2.9),
            avx2: Some(2.6),
            avx512: Some(2.2),
        };
        assert_eq!(c.for_level(0), Some(2.9));
        assert_eq!(c.for_level(1), Some(2.6));
        assert_eq!(c.for_level(2), Some(2.2));
        assert_eq!(c.for_level(7), Some(2.9)); // unknown levels: non-AVX
    }

    #[test]
    fn model_name_parsing() {
        assert_eq!(
            parse_model_name_ghz("Intel(R) Xeon(R) Gold 6132 CPU @ 2.60GHz"),
            Some(2.6)
        );
        assert_eq!(parse_model_name_ghz("AMD EPYC 7742 64-Core Processor"), None);
        assert_eq!(parse_model_name_ghz("Intel(R) Core(TM) i7-10875H CPU @ 2.30GHz"), Some(2.3));
        assert_eq!(parse_model_name_ghz("QEMU Virtual CPU version 2.5+"), None);
    }

    #[test]
    fn base_resolution() {
        // cpufreq base_frequency wins
        assert_eq!(resolve_base(Some(2.6), Some(2.6), Some(3.7)), Some(2.6));
        // model-name fallback only with real cpufreq data (max known)
        assert_eq!(resolve_base(None, Some(2.6), Some(3.7)), Some(2.6));
        // no max (e.g. domU): no base, no colour coding
        assert_eq!(resolve_base(None, Some(2.6), None), None);
        // last resort: 70% of max
        assert_eq!(resolve_base(None, None, Some(3.7)), Some(2.59));
        // nothing known
        assert_eq!(resolve_base(None, None, None), None);
    }
}
