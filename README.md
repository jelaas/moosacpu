# moosacpu

A CPU heat load-tester for **Debian 13 (trixie)** with a top-like per-CPU
display. Written in Rust with **zero crate dependencies**, statically linked
against **musl libc** so the binary runs on any Linux machine.

## What it does

* Load-tests **every CPU** — except one that is reserved for the display.
  The reserved CPU is never CPU 0, so CPU 0 always stays in the test.
* Burns **all parts of the core** to generate as much heat as possible:
  FPU (AVX-512, then AVX2+FMA, then scalar `mul_add` as fallbacks),
  integer ALUs and the L1/L2 cache — one worker thread per CPU, each pinned
  to its CPU with `sched_setaffinity`.
* Shows a top-like grid, refreshed **once per second**, with per CPU:
  * clock speed in **GHz with one decimal**,
  * temperature in **°C**,
  * a **+ / − / =** indicator showing whether the temperature is rising,
    falling or steady,
  * the clock **colour-coded against the CPU's real frequency limits**:
    **green** below the nominal base clock, **yellow** at/above base,
    **red** at/above a "full tilt" threshold. The threshold defaults to
    the **all-core turbo ceiling of the currently selected ISA**, read
    from the turbo ratio limit MSRs (`IA32_TURBO_RATIO_LIMIT` 0x1AD and
    its AVX2/AVX-512 variants 0x1AE/0x1AF, bits 63:56) when MSR access
    is available; otherwise 90% of the max turbo clock. The active
    threshold is shown in the header as `tilt:…` and can be forced with
    `--red-above`.
  * the temperature **colour-coded** (green / yellow / red) against the
    CPU's critical temperature, when one can be determined.
* The critical temperature (`tmax`) is read from hwmon (`temp*_crit`,
  `temp*_max`) and from critical thermal-zone trip points; it falls back to
  100 °C when the hardware does not report one.
* Per-core temperatures come from hwmon labels (`Core N` on coretemp /
  k10temp / zenpower). When only package-level sensors exist (IPMI
  `CPU1 Temp` / `CPU2 Temp`, `Package id N`, thermal zones), the right
  package temperature is shown for each CPU by matching `/proc/cpuinfo`
  `physical id` — so on a two-socket machine each CPU shows its own
  socket's temperature.
* Clock speeds come from cpufreq sysfs; where that is missing (for example
  in a Xen domU), the nominal `cpu MHz` from `/proc/cpuinfo` is shown
  instead, and the speed colour coding is unavailable (the guest's MHz
  value is static).
* **space** starts/stops the load test from the display — the load is **off
  at startup** and only begins after space is pressed; **i** cycles the
  burner ISA (scalar → avx2 → avx512, only through ISAs the CPU supports);
  **q** or **Ctrl-C** quits and prints the peak temperature reached per CPU.
* **Power and throttling indicators.** Package power draw is computed from
  the RAPL energy counters (`/sys/class/powercap/intel-rapl`) and shown
  with the PL1 power limit, per package. Throttling reasons are read per
  CPU from `IA32_THERM_STATUS` (MSR 0x19C via `/dev/cpu/N/msr`) and shown
  in the grid as **T** thermal, **P** power limit, **I** current limit,
  **X** cross-domain, with a summary line of how many CPUs throttle for
  which reason. When run as root the program loads the `msr` module
  itself (`modprobe msr`, ignored if it fails); without MSR access, the
  `thermal_throttle` sysfs event counters are used instead (**!** marks
  CPUs with throttle events, `thermal×N` / `power×N` counts them by
  reason).

```
moosacpu   cpus:16   load:ON   burning:15   display on CPU15*   isa:avx512   tilt:2.2G   tmax:100°C
space: start/stop  q: quit  i: switch isa     temp: cool / warm / hot (vs tmax)     trend: + heating, - cooling, = steady     speed: below base, at/above base, full tilt     *: display cpu
power: pkg0 141W/145W  pkg1 138W/145W

CPU 0  4.8GHz   CPU 1  4.8GHz   CPU 2  4.8GHz   CPU 3  4.8GHz   CPU 4  4.8GHz
 96°C +         95°C +         94°C =         96°C +         93°C -
CPU 5  4.8GHz   CPU 6  4.8GHz   CPU 7  4.8GHz   CPU 8  4.8GHz   CPU 9  4.8GHz
 95°C +         94°C +         92°C =         93°C +         91°C -
CPU10  4.8GHz   CPU11  4.8GHz   CPU12  4.8GHz   CPU13  4.8GHz   CPU14  4.8GHz
 94°C +         93°C +         92°C =         91°C =         90°C -
CPU15* 4.7GHz
 89°C =
```

## Building on Debian 13

```sh
sudo apt update && sudo apt install -y rustup gcc
rustup default stable
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
```

The result is a fully static binary (no dynamic loader, runs without any
libc on the target):

```sh
file target/x86_64-unknown-linux-musl/release/moosacpu
# ELF 64-bit LSB pie executable, x86-64, statically linked, stripped
```

Modern rustc links the musl target self-contained, so no extra packages are
needed. If your toolchain is older and linking fails, install the helper
toolchain (`sudo apt install musl-tools`) and retry.

Other musl targets work too (e.g. `aarch64-unknown-linux-musl`), although
AVX kernels are x86_64-only; other architectures use the scalar burners.

## Running

```sh
./target/x86_64-unknown-linux-musl/release/moosacpu
```

Options:

```
--cpu N    run the display on CPU N (default: highest-numbered CPU).
           N must not be 0 on multi-CPU systems: the display CPU is the
           only one not load-tested, and it must not be CPU 0.
--isa K    burner instruction set: avx512, avx2 or scalar
           (default: the best the CPU supports). Useful for comparing
           clock behaviour between vector widths.
--red-above G
           show clock speeds at or above G GHz in red. Default: the
           all-core turbo ceiling of the current ISA (from the turbo
           ratio MSRs when readable), else 90% of the max turbo clock.
           Below the nominal base clock is green, between base and
           the threshold yellow.
-h, --help show help
```

Keys:

```
space      start / stop the load test (the load is off at startup)
i          cycle the burner ISA: scalar -> avx2 -> avx512 -> scalar
q, Ctrl-C  quit
```

No root needed: reading sysfs and setting your own thread affinity both work
as a normal user.

## Notes and caveats

* **This is a stress test.** It deliberately drives every core at full power
  to raise temperatures. Don't run it on machines with poor cooling, and
  watch the display — the red temperature colour shows you are approaching
  `tmax`, and the throttle codes (T/P/I/X) plus a green (below-base) clock
  tell you when the CPU is throttling and why.
* **Server CPUs run below base clock under heavy vector loads by design.**
  On Skylake-SP and later Xeons (and similar), the CPU has separate
  "license" frequencies per instruction set: AVX-512 code runs below the
  nominal base frequency, AVX-2 slightly less so, and only scalar loads
  can reach the advertised max turbo — which itself is a *single-core*
  frequency. So on such hardware, an AVX-512 burn keeps the clocks green
  (below base) the whole time without any throttling being active. To
  tell design behaviour apart from real thermal/power throttling, compare
  runs with `--isa scalar`, `--isa avx2` and `--isa avx512` (or press `i`
  to cycle), and watch the temperatures and the power/throttle indicators.
* For live per-core throttle reasons, run as root — the program then loads
  the `msr` module itself; otherwise (or if the module cannot be loaded)
  the sysfs event counters are used and `!` marks CPUs with recent
  throttle events.
* Offline CPUs are shown dimmed and are skipped by the load test.
* On machines that expose only a package temperature sensor, every CPU
  shows the same package temperature.
* If the program is killed with SIGKILL it cannot restore the terminal;
  run `stty sane` (or `reset`) to fix a garbled terminal.
* Ctrl-C is handled internally (SIGINT and SIGTERM are caught as well) so
  the terminal is always restored on exit.

## Running under Xen

**To burn-test the hardware itself, boot it bare-metal** (without Xen, e.g.
a Debian 13 live/install image). That is the only configuration where
moosacpu sees all logical CPUs with the real two-package topology,
reads real clocks from cpufreq and real per-core temperatures from
`coretemp`, and can pin workers to physical cores. Under Xen the
temperature side is effectively unavailable:

* **dom0: load test works, but CPU temperatures do not.** Xen hides the
  `dts` CPUID flag from dom0 (check `/proc/cpuinfo` — `dts` is missing) and
  filters the thermal MSRs, so the `coretemp` driver cannot attach. This is
  deliberate: coretemp's model only makes sense when dom0 vCPUs map 1:1 to
  physical CPUs, which Xen cannot guarantee. Without coretemp there is no
  per-core temperature source, and server boards usually have no ACPI
  thermal zones either (the BMC owns those sensors). Workarounds, in order
  of preference:
  1. **`xenpm get-core-temp`** — Xen 4.21 and later can read per-core and
     package temperatures through the hypervisor itself. Not available in
     Xen 4.20 or earlier (XCP-ng has it backported since 8.3); on older
     Xen you would have to backport the patch series and rebuild Xen.
  2. **BMC/IPMI sensors** — with `ipmi_si` loaded, dom0 gets hwmon inputs
     labelled like `CPU1 Temp` / `CPU2 Temp`; moosacpu understands these
     labels and shows the right package temperature for each CPU (matched
     via `/proc/cpuinfo` `physical id`). Package-level only, not per-core.
  3. `dom0-cpuid=...` may re-expose `dts` to dom0, but Xen still filters
     the MSR accesses, so coretemp is not expected to work.
* **dom0_max_vcpus=4 is a separate problem.** It does not cause the missing
  temperatures, but it limits dom0 to 4 vCPUs with a *virtualised*
  topology (your cpuinfo shows `siblings: 4, cpu cores: 4, physical id: 0`
  for every CPU). moosacpu then only sees 4 CPUs and can only load-test 4
  vCPUs — nowhere near the 56 logical CPUs of the two packages. If you must
  run under Xen, drop the `dom0_max_vcpus` limit and add `dom0_vcpus_pin`
  so dom0's vCPUs are pinned 1:1 to the physical CPUs.
* **domU: load generation only.** No temperatures at all, no cpufreq
  interface (the nominal `cpu MHz` is shown instead), and affinity only
  pins vCPUs — the hypervisor decides which physical cores run them.
