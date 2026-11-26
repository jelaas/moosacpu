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
  * the clock in **red** when the CPU is running below its maximum clock,
  * the temperature **colour-coded** (green / yellow / red) against the
    CPU's critical temperature, when one can be determined.
* The critical temperature (`tmax`) is read from hwmon (`temp*_crit`,
  `temp*_max`) and from critical thermal-zone trip points; it falls back to
  100 °C when the hardware does not report one.
* Per-core temperatures come from hwmon labels (`Core N` on coretemp /
  k10temp / zenpower); when only a package sensor exists, its value is
  shown for every CPU.
* Clock speeds come from cpufreq sysfs; where that is missing (for example
  in a Xen domU), the nominal `cpu MHz` from `/proc/cpuinfo` is shown
  instead, and the below-max-speed (red) indicator is unavailable.
* **space** starts/stops the load test from the display — the load is **off
  at startup** and only begins after space is pressed; **q** or **Ctrl-C**
  quits and prints the peak temperature reached per CPU.

```
moosacpu   cpus:16   load:ON   burning:15   display on CPU15*   tmax:100°C
space: start/stop  q: quit     temp: cool / warm / hot (vs tmax)     trend: + heating, - cooling, = steady     red speed: below max     *: display cpu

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
-h, --help show help
```

Keys:

```
space      start / stop the load test (the load is off at startup)
q, Ctrl-C  quit
```

No root needed: reading sysfs and setting your own thread affinity both work
as a normal user.

## Notes and caveats

* **This is a stress test.** It deliberately drives every core at full power
  to raise temperatures. Don't run it on machines with poor cooling, and
  watch the display — the red clock indicator shows thermal throttling and
  the red temperature colour shows you are approaching `tmax`.
* Offline CPUs are shown dimmed and are skipped by the load test.
* On machines that expose only a package temperature sensor, every CPU
  shows the same package temperature.
* If the program is killed with SIGKILL it cannot restore the terminal;
  run `stty sane` (or `reset`) to fix a garbled terminal.
* Ctrl-C is handled internally (SIGINT and SIGTERM are caught as well) so
  the terminal is always restored on exit.

## Running under Xen

* **dom0: fully functional.** dom0 sees the physical CPUs, the cpufreq
  interface (P-states) and the hwmon/thermal sensors, so temperatures,
  clocks, throttling and physical CPU pinning all work. This is the right
  place to run a hardware burn-in. (If cpufreq is missing in dom0, make
  sure the Xen command line allows dom0 to drive P-states, e.g.
  `cpufreq=dom0-kernel`, or let Xen manage them with `cpufreq=xen`.)
* **domU: load generation only.** Guests have no access to temperature
  MSRs and no virtual thermal device, so temperatures show `--` and the
  colour coding is unavailable. There is also no cpufreq interface; the
  nominal `cpu MHz` from `/proc/cpuinfo` is shown instead, and the
  below-max-clock (red) indicator cannot work. `sched_setaffinity` only
  pins vCPUs — the hypervisor decides which physical cores run them, and
  only as many physical cores can be heated as the guest has vCPUs.
