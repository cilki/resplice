# Declarative binary patching with Rust

**resplice** takes "rewrite it in Rust" to a whole new level. It's a macro that
makes re-implementing sections of machine code in Rust (a little) more fun.

## Illustrative example

Take a trivial example that adds 1 + 1 in assembly:

```
0000000000001670 <main>:
    1670:       d10043ff        sub     sp, sp, #0x10
    1674:       b9000fff        str     wzr, [sp, #12]
    1678:       52800040        mov     w0, #0x2
    167c:       910043ff        add     sp, sp, #0x10
    1680:       d65f03c0        ret
```

Now let's reimplement it in Rust (probably with the help of a decompiler, in
practice):

```rust
use resplice_macros::Splice;

#[Splice(begin = 0x1670, end = 0x1684)]
fn add_one_plus_one() -> i32 {
    1 + 1
}
```

`begin`/`end` are **virtual addresses** and the range is half-open — `end` is
the address just past the last byte being replaced. Here the final `ret` sits at
`0x1680` and is four bytes long, so the whole function is `[0x1670, 0x1684)`.

What we get now is the original binary augmented with our custom function! If
we're adequately motivated, we can repeat this step iteratively until our entire
program is reverse engineered in Rust.

But, most likely, we only care about reversing a few specific sections.

## How it works

`Splice` compiles each annotated item into its own object-file section named
`.rspl.<begin>.<end>` (the `begin`/`end` **virtual addresses** in lowercase hex,
without the `0x`). The `resplice` tool reads those sections back out of the
compiled rlib and patches each one's bytes over `[begin, end)` in the target.

Real replacements are rarely self-contained — they call helpers, read `static`
data, or call libc. `resplice` resolves those relocations recursively:

- Referenced Rust code and read-only data are collected (transitively) and
  **injected into the target as a new segment**, then the references are fixed
  up to point at their injected addresses. The segment needs a program header:
  an unused `PT_NOTE` is converted into a `PT_LOAD` when the target has one,
  otherwise the program-header table is grown by one entry into the padding
  that follows it. When there is no such padding either, as in a shared
  library linked without a build ID or the output of an earlier `resplice`
  run, the table is copied, one entry longer, into the injected segment and
  the ELF header (and `PT_PHDR`) pointed at the copy. An *executable* whose
  table is moved needs Linux 5.18 or later to run: older kernels tell the
  program its table is in the first segment, wherever it actually is. (A
  shared library's table is found by the dynamic loader, which has no such
  assumption.) When the target has section headers, the injected code and
  data also get one, `.resplice`, so `objdump -d` disassembles them and
  `strip`/`objcopy` keep them. Without it, `strip` dropped the segment and the
  stripped program crashed on its first spliced call. Stripping still breaks a
  binary whose program-header table had to be moved, though: binutils expects
  that table at the start of its segment, not behind the injected code.
- Calls to symbols the target already **defines or imports** (e.g. a libc
  function reachable through the PLT) bind to the target's own addresses. A
  function the target imports without a PLT stub has no address there: a
  target built with `-fno-plt` calls its imports through the GOT, and only has
  a GOT slot for each. On aarch64 and x86-64 a call to one goes through a stub
  in the injected segment that jumps to whatever that slot holds. Two
  kinds of definition are reported rather than bound, because their `st_value`
  is not an address: an ifunc (`STT_GNU_IFUNC`), which carries its resolver, and
  a thread-local (`STT_TLS`), which carries an offset into the TLS block. A
  statically linked glibc defines `memcpy`, `memmove`, `memset` and `strlen`
  the first way and `errno` the second.
- The rlib's own symbols are read the same way, and the same rule applies to
  them: a definition whose `st_value` is not an offset into a section the
  closure can inject is reported rather than resolved. That covers a value past
  the end of the section it claims to be in, a common symbol (`SHN_COMMON`,
  which asks a linker to allocate the storage — `resplice` allocates none, so
  the reference would resolve to address 0), and a reserved or unresolvable
  `st_shndx`.

A target built with indirect-branch protection — `-mbranch-protection=bti` or
`=standard` on aarch64, `-fcf-protection` on x86 — says so in its
`.note.gnu.property`, and the loader then faults any indirect call or jump that
does not land on a `bti`/`endbr` instruction. Spliced code has none: a splice
overwrites the one at `begin`, and rustc does not emit them. So whenever a run
splices or injects code, the BTI (or IBT) bit of that note is cleared and the
patched image is mapped without that protection. Pointer authentication and
shadow stacks are left on; the replacement code needs nothing special for them.

That closure spans the whole rlib, not just the object file the splice itself
landed in. rustc compiles a crate into one object per codegen unit, partitioned
along module boundaries, so a `#[Splice]` in one module and the helper it calls
in another are in different members of the archive and reference each other by
name — splitting replacements across modules is fine.

The rlib is the replacement crate's alone, though: a helper moved into a
crate of its own that the replacement crate depends on is not in it, and a call
to it is refused naming that crate. Keep such helpers in the replacement crate,
or mark them `#[inline]`, which a release build compiles into every crate that
calls them.

What is *not* reachable is anything the rlib was not compiled from. Generic and
`#[inline]` code from `core` is instantiated into the rlib and works, but items
that only exist in a precompiled `core`/`std` (or any other crate's) rlib are
never read, so a splice cannot reach them. In practice that means the
`core::panicking` entry points, which is what a bounds check, an overflow check
or an `unwrap` compiles into:

```
error: relocation against "_RNvNtCs..._4core9panicking18panic_bounds_check" in
".rspl.4007e4.40084c": unresolved external symbol
"_RNvNtCs..._4core9panicking18panic_bounds_check": no member of the rlib defines
it, and the target neither defines nor imports it. [...]
```

So index with `get_unchecked`, do arithmetic with the `wrapping_*` methods, and
avoid `unwrap`. Build with `--release` (a debug build has `debug_assertions` and
overflow checks on, both of which panic), and add `panic = "abort"` to the
profile to drop the unwind guard rustc can otherwise put on the `extern "C"`
replacement — itself a call into `core`:

```toml
[profile.release]
panic = "abort"
```

The same goes for the C library routines rustc calls on its own: a copy, fill
or byte comparison too large to inline (a big struct or array moved by value,
`copy_from_slice`, `[0; N]`, `==` between byte arrays) compiles into a call to
`memcpy`, `memmove`, `memset`, `memcmp` or `bcmp`, and a loop that counts the
bytes of a C string up to its NUL (`while *p.add(n) != 0 { n += 1 }`, or
`CStr::from_ptr`) compiles into a call to `strlen`. Those bind to the target's
own when it imports them. A `bcmp` also binds to the target's `memcmp`, and a
`memcpy` to its `memmove`, when the target offers only that one: `memcmp` does
everything `bcmp` is called for and `memmove` everything `memcpy` is, and a C
program compares buffers with `memcmp` where rustc calls `bcmp`. When the
target offers neither, define the one named in the error in the replacement
crate, as a plain byte loop:

```rust
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    let mut i = 0;
    while i < n {
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
    dst
}
```

A call the replacement does make can turn into one to a routine it never
named. LLVM knows what `printf` and its relatives do, and rewrites a call whose
format it can see, and whose result is unused, into a cheaper routine:
`printf("%s\n", s)` into `puts(s)`, `printf("x")` into `putchar`, `fprintf` into
`fputs`, `fputc` or `fwrite`, `sprintf(d, "%s", s)` into `strcpy`. A C target
that does all its output through `printf` imports none of those, so the splice
fails on a `puts` it never called. Put `#![no_builtins]` at the top of the
replacement crate's `lib.rs` to keep each call as written (it also stops the
`strlen` rewrite above):

```rust
#![no_builtins]

unsafe extern "C" { fn printf(fmt: *const u8, ...) -> i32; } // imported by the target
```

Floating point reaches the C library too: `%` between two floats compiles into
a call to `fmod` (`fmodf` for `f32`), and the float methods the CPU has no
instruction for (`sin`, `exp`, `ln`, `powf`, `atan2`, `cbrt`, ...) into calls to
the libm routine of the same name. A C target that does no such math itself
imports none of them, so define the one named in the error in the replacement
crate (the `libm` crate's source for it can be copied in; depending on that
crate does not help, since its rlib is never read), or compute the value
without it.

Atomics are the same story on aarch64 Linux. There an atomic read-modify-write
(`fetch_add`, `swap`, `compare_exchange` on any `Atomic*`) compiles into a call
to an *outline-atomics* helper such as `__aarch64_ldadd4_relax`, which normally
comes from `compiler_builtins` and so cannot be reached. Have rustc inline the
atomic instead, with `-C target-feature=+lse` if the machine the target runs on
has the ARMv8.1 LSE atomics, or `-C target-feature=-outline-atomics` (which
rustc warns is unstable, but accepts) for a loop that runs on any aarch64:

```sh
RUSTFLAGS="-C target-feature=-outline-atomics" cargo build --release
```

So is arithmetic the CPU has no instruction for. `/` and `%` on `u128`/`i128`,
`as` between a float and a 128-bit integer, and `powi` with a variable exponent
compile into calls to compiler runtime helpers such as `__udivti3`,
`__floatuntidf` or `__powidf2` (on a 32-bit target, 64-bit division and
software floating point do too). Those come from `compiler_builtins` as well,
so do the arithmetic at a width the CPU handles instead (split a `u128` into
`u64` halves, write `powi` as a multiplication loop), or define the helper
named in the error in the replacement crate in those narrower operations --
one written with the operation it implements compiles into a call to itself.

Leave `lto` out of that profile, though. With link-time optimization on, rustc
stops compiling the crate and writes LLVM bitcode into the rlib instead, for the
linker's plugin to compile later — and `resplice` *is* the linker here, so there
is no machine code left for it to splice. It says so rather than reporting an
unpatched binary as a successful run:

```
error: archive member "mycrate-...-cgu.0.rcgu.o" holds LLVM bitcode rather than
machine code, so there are no compiled splices in it to read. [...] Build the
replacement crate with LTO off: `lto = false` in the Cargo profile you built it
with (`lto = true`, `"fat"` and `"thin"` all produce this), and no
`-C linker-plugin-lto` in `RUSTFLAGS`
```

When a replacement is **larger than `[begin, end)`**, it does not have to fit:
the full function is relocated into the injected segment and a jump (trampoline)
is written at `begin` to reach it, so `[begin, end)` only needs room for the
jump.

One run applies every `#[Splice]` in the rlib, so a crate can replace as many
ranges of the target as it likes. Two splices claiming *overlapping* ranges
cannot both survive — each patch NOP-fills the whole of its own region, so
whichever was written last would erase part of the other — and are refused
before anything is written:

```
error: splices 0x1000..0x1020 and 0x1010..0x1030 overlap; each one NOP-fills its
whole region, so they would overwrite each other
```

## Usage

`resplice` is a single binary; `cargo build --release` in this repository leaves
it at `target/release/resplice`.

Write your replacements in a library crate that depends on `resplice-macros`:

```rust
use resplice_macros::Splice;

#[Splice(begin = 0x1000, end = 0x1020)]
fn my_replacement_function() -> i32 {
    // Your Rust implementation here
    42
}
```

`#[Splice]` adds `pub` and `extern "C"` when they are absent, so a plain `fn`
works and the replacement still matches the calling convention the target's
caller expects. An explicitly written visibility or ABI is left alone. It also
exports the item with `#[unsafe(no_mangle)]`, so writing that yourself is
harmless, and places it in its own `.rspl` section, so a `link_section` of
your own is refused.

Build it to an rlib and apply it to the target binary:

```sh
cargo build --release              # produces target/release/libyourcrate.rlib
resplice ./original-binary target/release/libyourcrate.rlib ./patched-binary
./patched-binary                   # runnable: it keeps the original's mode
```

The patched copy is written with the permissions of the original binary, so an
executable in gives an executable out and there is no `chmod` step.

See `examples/adder` for a complete crate.

### Replacing data, not just code

`#[Splice]` also applies to a `static`, whose initializer bytes replace
`[begin, end)` byte-for-byte — handy for rewriting a table baked into the
original image without touching any code:

```rust
#[Splice(begin = 0x2ec70, end = 0x2ec78)]
static PRICES: [u32; 2] = [100, 200];
```

Give the static a `repr(C)` type so its layout is exactly what you wrote. Unlike
a function, a data splice has to match its range *exactly* — neither way out
that `resplice` has for code means anything for data, so a mismatch is an error
rather than a patch:

```
error: data splice 0x2ec70..0x2ec78 is 32 bytes but its range is 8; a `static`
splice replaces its range byte-for-byte, so the two have to match exactly --
adjust `begin`/`end` or the size of the `static`
```

An oversized one would be relocated into the injected segment and reached by a
jump written at `begin`, leaving a branch instruction where the target expects a
table; an undersized one would have the rest of its range filled with NOP
*instructions*. Any other kind of item is a compile error — `#[Splice]` accepts
only `fn` and `static`, and not a `fn` generic over types or consts (including
one taking an `impl Trait` argument, or a method of a generic `impl<T>`), which
rustc emits no code for until something instantiates it. Nor an `async fn`,
whose compiled code only builds a future and returns it without running the
body. A method of an `impl` that is not generic is spliced like any other `fn`.

The range also has to be one the image actually holds bytes for. A
zero-initialized table lives in `.bss`, which the loader creates out of nothing
rather than reading — so its addresses are mapped (the RW segment's `p_memsz`
covers them, which is what `readelf -l` shows) but not file-backed, and there is
nothing there to replace:

```
error: 0x420040 is in the zero-filled tail (`.bss`) of the PT_LOAD at
0x41fdc8..0x420140: that segment is backed by the file only up to 0x420038, and
the loader zeroes the rest out of nothing, so there is no byte in the image at
0x420040 to patch. [...]
```

Give such a table its values from a code splice instead.

The reverse mix-up is refused too. A `fn` splice is code, so its range has to
be in a segment the loader maps executable (`E` in `readelf -l`); one whose
`begin`/`end` are the address of a table in `.data` would only overwrite that
table with instructions that never run:

```
error: splice 0x420030..0x420040: code splice 0x420030..0x420040 is in the
PT_LOAD at 0x41fdc8..0x420048, which is mapped `RW` -- not executable, [...]
```

An executable segment is not all code, though. On aarch64 (and on x86-64
linked with `-z noseparate-code`) the one `R E` segment also holds `.rodata`,
`.dynsym` and `.eh_frame`, so when the target has section headers a `fn`
splice is also refused if it overlaps an allocated section that is not code:

```
error: splice 0x9b8..0x9c8: code splice 0x9b8..0x9c8 overlaps `.rodata` at
0x9b8..0x9e4, which is not code: [...]
```

A `fn` splice also has to stay within one function. When the target has a
symbol table, a range that covers the entry of another function anywhere past
its `begin` (an `end` beyond the first instruction of the *next* function, say)
is refused, since every call to that function would land in the middle of the
replacement:

```
error: splice 0x830..0x83c: code splice 0x830..0x83c covers the entry of `f` at
0x838, which is not where the range begins: [...]
```

And no splice, `fn` or `static`, may overwrite the ELF header or the
program-header table, which the first segment usually maps too; the loader
needs both to load the patched binary at all.

### Callers that rely on more than the calling convention

`extern "C"` gives a replacement the platform's calling convention, and that is
all a caller is normally entitled to assume. GCC's callers can assume more. With
`-fipa-ra`, which is on at `-O2`, a caller that can see the body of the function
it calls keeps values in the registers that body happens not to touch, even the
ones the convention says a call may overwrite. That applies whenever the callee
is defined in the same source file as its caller (or anywhere, under LTO). The
one exception is an exported function of a shared library, which can be
interposed. A replacement that uses one of those registers, as compiled
Rust is free to, overwrites a value its caller still needs. The splice applies
without an error, and the patched program crashes or misbehaves later in the
*caller*:

```
00400680 <main>:
  400680:  mov  x8, x1          // argv, kept in x8 across the call ...
  4006b0:  bl   400840 <sum>    // ... because the original `sum` never writes x8
  4006c0:  ldr  x0, [x8, #8]    // segfaults once the replacement has used x8
```

`resplice` cannot detect this, because it never sees the callers. If a splice
breaks its caller this way, check the caller's disassembly for registers that it
sets before the call and reads after it. Then put a naked wrapper at `begin` that
saves those registers around a call to the real implementation. The wrapper
leaves the argument registers alone, so the arguments reach `sum_impl` as they
arrived. Here, on aarch64:

```rust
use resplice_macros::Splice;

#[inline(never)]
extern "C" fn sum_impl(a: *const i32, n: i32) -> i32 { /* ... */ }

#[Splice(begin = 0x400840, end = 0x40089c)]
#[unsafe(naked)]
pub extern "C" fn sum() {
    core::arch::naked_asm!(
        "stp x29, x30, [sp, #-96]!",
        "mov x29, sp",
        "stp x8, x9, [sp, #16]",   // x8-x17: the registers a call may
        "stp x10, x11, [sp, #32]", // overwrite, other than the argument
        "stp x12, x13, [sp, #48]", // registers x0-x7
        "stp x14, x15, [sp, #64]",
        "stp x16, x17, [sp, #80]",
        "bl {imp}",
        "ldp x8, x9, [sp, #16]",
        "ldp x10, x11, [sp, #32]",
        "ldp x12, x13, [sp, #48]",
        "ldp x14, x15, [sp, #64]",
        "ldp x16, x17, [sp, #80]",
        "ldp x29, x30, [sp], #96",
        "ret",
        imp = sym sum_impl,
    )
}
```

The wrapper does not save the argument registers. Under `-fipa-ra` the caller
may still expect them back unchanged if the original never wrote them, so save
them too when the caller's disassembly reads them after the call.

### Placing the injected segment

By default the injected segment is mapped one page past the end of the target's
image — one *target* page, which is 64K on a typical aarch64 image rather than
4K. That is only safe when nothing else claims that address, and often
something does: a binary whose allocator hands out memory from the end of
`.bss` will overwrite the injected code and data on its first large allocation.
Pass a known-free address instead:

```sh
resplice --inject-base 0x1c0000 ./original-binary ./lib.rlib ./patched-binary
```

The address must be aligned to the target's page size — the largest `p_align`
among its `PT_LOAD` segments, which is 64K for a typical aarch64 image rather
than 4K. (A target whose segments are not page-aligned at all, such as one
linked `-n` or `-N`, counts as 64K on aarch64 and 4K elsewhere.) `resplice`
rejects a misaligned base instead of emitting a binary the loader would refuse,
and likewise rejects a base that is aligned but not free —
one whose segment would be mapped over the target's own image, which the loader
either refuses outright or loads into a program with its code overwritten:

```
error: injected segment 0x400000..0x400010 would be mapped over the target's own
PT_LOAD at 0x400000..0x4009d4 (both round out to pages of 0x10000, so
0x400000..0x410000 overlaps 0x400000..0x410000); choose an --inject-base that is
free in the target's address space
```

The base also has to be within *reach* of the splices. A splice addresses its
injected helpers and constants relative to its own address, through relocation
fields narrower than a pointer — 32 bits on x86-64, so ±2GB, and only ±128MB
for an aarch64 `bl` — and the trampoline of an oversized splice is the same
width. A base further away than the field can express is rejected rather than
written with its high bits dropped:

```
error: trampoline at 0x401000 cannot reach its target 0x100000020; choose an
--inject-base within reach of the splice: PC-relative displacement 0xffbff01b
does not fit the signed 32-bit field this relocation writes; truncating it would
leave the reference pointing at an unrelated address. The symbol is too far from
the relocated site -- when either of them is in the injected segment, choose an
--inject-base closer to the splice
```

An aarch64 `bl` or `adrp` that cannot reach is refused the same way, with the
distance signed (`-0x7ffffef94c` is that far *behind* the reference).

### What the injected segment can hold

The segment is mapped read+execute, so only data that is immutable at run time
can go in it. That is not the same as "not `SHF_WRITE`": an immutable `static`
holding references (`static NAMES: [&[u8; 4]; 2] = [&A, &B]`) is emitted into
`.data.rel.ro`, and so are the `core::panic::Location` records behind a bounds
check. Those are writable only for as long as a dynamic linker needs to
relocate them — `resplice` resolves their pointers statically — so they are
injected like any other `.rodata`. (In a position-independent target those
pointers are absolute addresses nothing relocates, so there such a `static` is
refused instead; see below.)

Data that really is mutable at run time (`static mut`, `.bss`) is still
unsupported and reported as an error:

```
error: splice references writable section ".data._ZN4demo5COUNT17h…E.0";
injecting writable data (mutable statics/.bss) is not yet supported
```

Neither is a thread-local (`thread_local!`): it lives in each thread's TLS
block, which `resplice` cannot add to, so it is refused by name too.

### Position-independent targets

A target the loader maps at a base of its own choosing — a PIE executable,
which is what `cc` and every other mainstream toolchain produce by default, or a
shared library — can be spliced, with one restriction.

The addresses in such an image, and so the `begin`/`end` you read out of a
disassembly of it, are link-time *offsets*; at run time everything sits at those
offsets plus a base picked per process. Everything `resplice` resolves is a
link-time value, and whether that survives depends on what the reference holds:

- A **PC-relative** reference survives unchanged. The splice, the injected
  segment and the target's own code are all shifted by the same amount, so the
  distance between any two of them is what it was. That covers calls into
  injected helpers, calls to functions the target imports through its PLT, the
  `adrp`/`lea` form of a data reference, and the trampoline of an oversized
  splice — the bulk of what a replacement compiles into. A load through the
  GOT is turned into one of these (`adrp`+`ldr` becomes `adrp`+`add`, `mov`
  becomes `lea`), which is how a splice reaches a global the target defines:
  rustc always goes through the GOT for an `extern` static. The exception is
  a global the target itself loads through a GOT slot of its own (a
  `GLOB_DAT` dynamic relocation), which a shared library does for every global
  it exports or imports. The splice loads through that slot too, so it sees
  whichever definition the loader picked, such as the executable's copy of a
  library global, and it can reach a global the target only imports, like
  `stdout`.

  ```rust
  unsafe extern "C" { static mut counter: i32; } // defined by the target

  #[Splice(begin = 0x900, end = 0x920)]
  unsafe fn bump(x: i32) -> i32 {
      unsafe {
          counter = counter.wrapping_add(x);
          counter
      }
  }
  ```

- An **absolute** address does not. `resplice` emits no dynamic relocations, so
  nothing corrects it once the image is loaded. Such a reference is refused
  rather than written:

```
error: relocation against ".rodata._ZN4play1A17h..E" in
".data.rel.ro._ZN4play5NAMES17h..E": the target is position-independent
(ET_DYN), so the loader maps it at a base chosen at run time, but relocation
type 257 writes the absolute address 0x40010 -- a link-time offset that nothing
relocates once the image is loaded [...]
```

What needs an absolute address is a `static` that *stores* one — a reference, a
`&str`, a function pointer, or a table of any of those:

```rust
static A: [u8; 4] = *b"abcd";
static NAMES: [&[u8; 4]; 2] = [&A, &A];  // two absolute pointers
```

So either keep those out of the data a splice can reach (index a byte array
rather than a slice of references), or splice a target linked at fixed
addresses (`cc -no-pie`).

Hand-written assembly can ask for an absolute address as well. On aarch64 a
literal-pool load (`ldr x9, ={sym}`) and a `movz`/`movk` sequence over
`#:abs_g2:{sym}`, `#:abs_g1_nc:{sym}`, `#:abs_g0_nc:{sym}` in a `naked_asm!`
both resolve against a target linked at fixed addresses, and are refused the
same way against a position-independent one. There, write `adrp x9, {sym}` and
`add x9, x9, :lo12:{sym}` instead.

The one place a splice *can* store an address is where the target already
stores one. A position-independent target keeps a pointer as a word plus a
dynamic relocation (an `R_*_RELATIVE` in `readelf -r`, or an entry of the
packed `DT_RELR` table), and the loader computes the word from that relocation
before the program runs. A `static` splice that stores a pointer of its own in
such a word has the target's relocation aimed at the new address, so a table of
strings or handlers can be replaced by one of the same shape (on x86-64 and
aarch64):

```rust
// The target's `op_t ops[2] = { inc, dbl };`: two relocated pointers.
unsafe extern "C" { fn dbl(x: i32) -> i32; } // the target's own
extern "C" fn triple(x: i32) -> i32 { x.wrapping_mul(3) }

#[Splice(begin = 0x20038, end = 0x20048)]
static OPS: [unsafe extern "C" fn(i32) -> i32; 2] = [triple, dbl];
```

Nothing *else* can go in such a word. Whatever the file holds there, the loader
overwrites it on the way into `main`, so plain bytes over a relocated pointer
are refused rather than reported as applied:

```
error: data splice 0x20048..0x20068 covers 0x20048..0x20050, which the dynamic
loader overwrites at startup: the target has an `R_*_RELATIVE` relocation,
which stores the load base plus its own addend there and ignores what the file
holds. [...]
```

To change only the fields between the pointers of a table of structs, give
each field a splice of its own; a range can be as narrow as one `i32`. A word
the loader binds to a *symbol* cannot be replaced either way: a pointer to
something the target imports, or, in a shared library, to a function it
exports.

LLVM can build such a table without being asked. A `match` whose arms only
pick a value, or a loop over a constant table that it can see all of, may
compile into a lookup table of addresses. That table is in a section named
`.data.rel.ro..Lswitch.table.<fn>`, and the refusal names it. Build the
replacement crate with `RUSTFLAGS="-C jump-tables=no"` to keep the `match` as
code.

A `dyn Trait` is the same story. A call through a `&dyn Trait` or
`Box<dyn Trait>` that LLVM cannot devirtualize loads the method from the type's
vtable, and the vtable is a table of method addresses that rustc emits as an
anonymous constant (`.data.rel.ro..Lanon.<hash>.<n>`). The refusal says when
that constant is a vtable. Take the value as a generic parameter instead
(`impl Trait` or `<T: Trait>`), which calls the method directly, or put the
types in an `enum` and `match` on it:

```rust
fn run(op: impl Op, x: i32) -> i32 { op.apply(x) }  // not `op: &dyn Op`
```

### Cross-compiling for another architecture

The replacement crate must be compiled for the **same** architecture as the
target binary. [`cross`](https://github.com/cross-rs/cross) makes this a
one-liner — it runs the Rust toolchain for the chosen target inside a container,
so no local cross toolchain is required:

```sh
cargo install cross
cross build --release --target aarch64-unknown-linux-gnu
# -> target/aarch64-unknown-linux-gnu/release/libyourcrate.rlib
resplice ./aarch64-binary \
    target/aarch64-unknown-linux-gnu/release/libyourcrate.rlib \
    ./patched
```

`resplice` refuses an rlib whose architecture or byte order differs from the
target's rather than splicing in machine code the target cannot run:

```
error: rlib is aarch64 (LE, 64-bit) but target is x86-64 (LE, 64-bit)
```

## Supported targets

The target must be an **ELF** image; anything else is rejected while loading.
Within ELF, how far support goes varies by architecture:

| Architecture | Status |
| --- | --- |
| x86-64 | Exercised end-to-end by the test suite |
| AArch64 | Exercised end-to-end by the test suite |
| ARM (32-bit) | A32 code only, no Thumb. Relocation encoders written from the ABI, unit-tested only |
| MIPS / MIPS64 (LE and BE) | As ARM, plus the gaps below |
| x86 (32-bit) | Detected, but mis-linked — see below |

`tests/resplice.test` builds its throwaway target out of host assembly, so one
run covers whichever of x86-64 or AArch64 it runs on; covering both means
running it on both. AArch64 is worth running specifically because its 64K
`p_align` is what exercises the non-4K segment layout.

Known gaps:

- **Thumb (T32) code on 32-bit ARM** cannot be spliced. Everything `resplice`
  writes there is A32 (the NOP fill, the trampoline, the relocations it
  resolves), and the target enters a range in the instruction set of the
  function it held. So a splice compiled as Thumb is refused, and so is a range
  the target's symbol table marks as Thumb code: a function symbol with bit 0
  of its address set, or a `$t` mapping symbol. Build the replacement crate for
  an `arm*` triple (`armv7-unknown-linux-gnueabihf`), not a `thumb*` one, and
  replace the target's A32 functions only. A stripped target has no such marks,
  and there only a range off a 4-byte boundary is caught. An A32 splice can
  still *call* a Thumb function, the target's or one of the crate's own: its
  `bl` becomes the `blx` a linker would have made it. Two calls cannot be made
  that way and are refused: one in tail position, which compiles into a `b`
  that cannot switch instruction set, and any from a crate compiled for
  ARMv4T, which has no `blx`. Make those through a function pointer.
- **MIPS `$gp`-relative GOT relocations** (`R_MIPS_GOT16` and friends) index
  the target's own GOT, which the injected segment cannot extend, so they are
  rejected rather than mis-resolved. Splices that only call target-*defined*
  symbols are the reliable path on MIPS.
- **32-bit x86** object files are decoded with the x86-64 relocation table,
  where the type numbers mean different things (`R_386_32` and `R_X86_64_64`
  are both type 1). An i386 rlib with absolute relocations is therefore
  mis-linked; treat i386 as unsupported until that is fixed.
