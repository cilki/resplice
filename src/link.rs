//! Turn a compiled reimplementation rlib into concrete patches for a target
//! binary.
//!
//! A `#[Splice]` function is emitted into a `.rspl.<begin>.<end>` section, but
//! its machine code is rarely self-contained: it may `call` a helper, read a
//! `static`, or call a libc function. Those references appear as *relocations*
//! against symbols living in other sections (or in the target binary). Copying
//! the section bytes verbatim would leave those references dangling.
//!
//! This module acts as a small static linker for that job:
//!
//! 1. Read every object member of the rlib and find its splice sections.
//! 2. Recursively collect the sections those splices reference (their helpers,
//!    their helpers' `.rodata`, and so on) — the transitive closure. The
//!    closure spans the whole archive: rustc splits a crate into one object
//!    member per codegen unit, so a splice and the helper it calls routinely
//!    live in different members and reference each other by symbol name.
//! 3. Lay the collected sections out in a fresh region, assign them virtual
//!    addresses, and synthesize GOT slots for `GOTPCREL`-style references.
//! 4. Resolve every relocation — to an injected section, to a symbol the target
//!    already defines or imports, or else error — and apply it.
//! 5. Inject the collected bytes as a new segment and patch each splice's
//!    resolved code into its `[begin, end)` range.
//!
//! Nothing is written to the target until step 5, so the checks that a splice
//! cannot survive — two splices claiming overlapping ranges, a `static` whose
//! size does not match its range, a range not wholly backed by one `PT_LOAD` —
//! fail with no output file rather than a half-patched one.

use anyhow::{anyhow, bail, Context, Result};
use object::read::archive::ArchiveFile;
use object::read::elf::{ElfFile, FileHeader, SectionHeader};
use object::elf::RelocationType;
use object::{
    Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, SectionKind,
};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::arch::{self, Endian};
use crate::{Architecture, Binary, LoaderFill, LoaderSlot};

/// The rlib's bytes, however we got hold of them.
///
/// Everything downstream borrows from this -- section names, symbol names, the
/// section contents the closure injects -- so it is one buffer for the whole
/// link, read once and held until the patches are written.
enum Rlib {
    /// The file, mapped. See [`map_rlib`].
    Mapped(memmap2::Mmap),
    /// The file's bytes in memory, for an rlib that cannot be mapped.
    Read(Vec<u8>),
}

impl std::ops::Deref for Rlib {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Rlib::Mapped(map) => map,
            Rlib::Read(data) => data,
        }
    }
}

/// Get at an rlib's bytes, mapping the file rather than reading it where that
/// is possible.
///
/// Only the archive's object members are ever looked at, and they are the
/// smaller part of what rustc writes: a crate compiled the way `cargo build`
/// compiles one carries its `lib.rmeta` in the same archive, 14MB of an 18MB
/// rlib for a crate of a few thousand splices. Reading the archive copies all
/// of that into the process; mapping it means the metadata's pages are never
/// faulted in at all, because nothing touches them. Of the members that *are*
/// read, only the headers, symbol tables and the handful of sections a splice
/// reaches get touched, so the saving is not limited to `lib.rmeta`.
///
/// Mapping is `unsafe` because the mapping is a window onto a file another
/// process may still be writing: a truncation under the map turns a read into
/// `SIGBUS` rather than the short buffer `fs::read` would have produced. The
/// rlib is a build artifact the caller has just finished compiling, so this is
/// the same bet every linker makes about its inputs.
///
/// Not every input can be mapped, though -- a zero-length file, a pipe passed
/// as `<(...)`, a filesystem that refuses `mmap` -- and all of those are inputs
/// `fs::read` handles. Mapping failure is therefore not an error, just a reason
/// to read the file the slow way.
fn map_rlib(path: &Path) -> Result<Rlib> {
    let ctx = || format!("failed to read rlib {path:?}");
    let file = fs::File::open(path).with_context(ctx)?;
    match unsafe { memmap2::Mmap::map(&file) } {
        Ok(map) => Ok(Rlib::Mapped(map)),
        Err(_) => Ok(Rlib::Read(fs::read(path).with_context(ctx)?)),
    }
}

/// Decide what a member of the rlib that `object` could not parse means:
/// `Ok(())` for one the link is right to leave out, an error for one it was
/// supposed to read.
///
/// Not every member is an object file. rustc puts the crate's metadata in the
/// same archive, and on the targets where that is a raw blob rather than an
/// object there is nothing in it for a linker to read -- so a member that
/// cannot be parsed has to be skipped rather than refused.
///
/// Skipping *every* such member is how this started, and it hides the opposite
/// case: an object member that is damaged, or that holds something other than
/// machine code, is silently left out of the link. The splices compiled into
/// it, and the helpers and `static`s its siblings reference in it, are then
/// simply absent -- so `resplice` patches whichever splices the members that
/// did parse happened to carry, reports exactly that many as applied, and exits
/// successfully. A one-member rlib produced nothing but a "no splices found"
/// warning next to an unpatched copy of the target (an rlib with no splice in
/// it is refused now; see [`link_rlib`]).
///
/// Two things mark a member as one that had to parse:
///
/// - `object` recognizes its container format, so it really is an object file
///   and the failure is in its contents -- a truncated or otherwise damaged
///   member, which is what a half-written rlib has.
/// - Failing that, its name: rustc names each codegen unit's member `*.o`,
///   while the metadata member is `lib.rmeta`. This catches a member whose
///   damage reaches the magic at its start, and LLVM bitcode (a container
///   `object` does not read at all), which link-time optimization puts in a
///   `*.o` member in place of machine code.
fn unparseable_member(name: &str, data: &[u8], err: object::Error, target: &Binary) -> Result<()> {
    /// Magic of a bare LLVM bitcode module, and of the wrapper form that
    /// carries one (`0x0b17c0de`, little-endian).
    const BITCODE: [&[u8]; 2] = [b"BC\xc0\xde", &[0xde, 0xc0, 0x17, 0x0b]];

    if !name.ends_with(".o") && object::FileKind::parse(data).is_err() {
        return Ok(());
    }
    // What a `wasm32` build puts in its members. `object` is built without
    // its wasm reader, so this is not an object it can parse, and the refusal
    // below would call it damaged -- with "rebuild" as the remedy, which only
    // rebuilds the same wasm.
    if data.starts_with(b"\0asm") {
        return Err(foreign_object("WebAssembly", "wasm", target));
    }
    if BITCODE.iter().any(|magic| data.starts_with(magic)) {
        bail!(
            "archive member {name:?} holds LLVM bitcode rather than machine code, so \
             there are no compiled splices in it to read. A crate compiled with \
             link-time optimization is left as bitcode for the linker's LTO plugin to \
             compile, and `resplice` is the linker here -- it needs the machine code. \
             Build the replacement crate with LTO off: `lto = false` in the Cargo \
             profile you built it with (`lto = true`, `\"fat\"` and `\"thin\"` all \
             produce this), and no `-C linker-plugin-lto` in `RUSTFLAGS`"
        )
    }
    bail!(
        "failed to parse archive member {name:?} of the rlib: {err}. Skipping it would \
         leave every `#[Splice]` compiled into it, and every helper and `static` the \
         other members reference in it, out of the link -- so the splices that do \
         resolve would be patched and reported as a successful run, with the rest of \
         the crate silently missing. Rebuild the rlib"
    )
}

/// A splice that has been applied to the target, for reporting.
#[derive(Debug)]
pub struct Applied {
    pub begin: u64,
    pub end: u64,
    pub code_len: usize,
    /// True when the replacement did not fit in `[begin, end)` and was placed in
    /// the injected segment, with a jump written at `begin` to reach it.
    pub trampoline: bool,
}

/// One patch to write into the target: `code` at `[begin, end)`, NOP-filled.
struct Patch {
    begin: u64,
    end: u64,
    code: Vec<u8>,
    /// File offset of `begin`, checked to be file-backed for the whole region
    /// (and mapped executable for a code splice) before the link resolved
    /// anything. See [`link_objects`].
    offset: usize,
    trampoline: bool,
}

/// One `R_*_RELATIVE` dynamic relocation of the target to point somewhere
/// else: `addend`, written over the `r_addend` at file offset `addend_off`.
/// See [`loader_overwrites`].
struct Retarget {
    addend_off: usize,
    addend: u64,
}

/// Read `rlib_path`, resolve every splice's relocations against `binary` (and
/// the sections the splices reference), inject the referenced code/data as a new
/// segment, and patch each splice into place.
pub fn link_rlib(binary: &mut Binary, rlib_path: &Path) -> Result<Vec<Applied>> {
    let data = map_rlib(rlib_path)?;
    // An ELF file in the rlib's place is either the target, given twice or
    // second, or the replacement crate built as something other than an rlib
    // (a `cdylib`'s `.so`). `object` would only call it an unsupported archive
    // identifier, which names neither the file nor the mistake.
    if data.starts_with(b"\x7fELF") {
        bail!(
            "rlib {rlib_path:?} is an ELF file, not an rlib (an `ar` archive). The \
             arguments are `resplice <ORIGINAL_BINARY> <RLIB> <OUTPUT_BINARY>`, rlib \
             second; if this is the replacement crate's build output, build it with \
             `crate-type = [\"rlib\"]` and pass `target/release/lib<crate>.rlib`"
        );
    }
    let archive = ArchiveFile::parse(&*data)
        .with_context(|| format!("failed to parse rlib {rlib_path:?} as an `ar` archive"))?;

    // Every object member of the archive, kept alive together, and not just
    // the ones that carry a splice section: a splice's helpers and `static`s
    // do not have to live in the same member it does. rustc compiles a crate
    // into one object per codegen unit, split along module boundaries -- 16 of
    // them for `--release` and 256 for a debug build -- so a `#[Splice]` in
    // one module and the `fn` it calls in another end up in different members,
    // referencing each other through an undefined symbol that only the rest of
    // the archive can resolve.
    let mut objs = Vec::new();
    for member in archive.members() {
        let member = member.context("failed to read archive member")?;
        let member_data = member.data(&*data).context("failed to read member data")?;

        match object::File::parse(member_data) {
            Ok(obj) => objs.push(obj),
            // Not every member of an rlib is an object file, so a parse
            // failure is only an error for one that was meant to be: see
            // [`unparseable_member`].
            Err(e) => {
                let name = String::from_utf8_lossy(member.name()).into_owned();
                unparseable_member(&name, member_data, e, binary)?;
            }
        }
    }

    // Virtual address the injected segment will be mapped at. All injected
    // sections across all object members share this single segment -- one run
    // injects once, so `base + blob.len()` is always the next free virtual
    // address.
    let base = binary.injected_base()?;

    let mut blob: Vec<u8> = Vec::new();
    let mut patches: Vec<Patch> = Vec::new();
    let mut retargets: Vec<Retarget> = Vec::new();
    let has_code = link_objects(&objs, binary, base, &mut blob, &mut patches, &mut retargets)?;

    // An rlib with nothing to splice used to go through: a warning on stderr,
    // `applied 0 splice(s)` on stdout, an unchanged copy of the target at the
    // output path and exit status 0 -- the one outcome everything else here
    // refuses to produce. It is reached by handing the tool the wrong file: the
    // rlib of a helper crate rather than the replacement crate's, a stale path
    // in a workspace, or every `#[Splice]` behind a `#[cfg]` that was off. The
    // `./patched` that follows then tests the original.
    if patches.is_empty() {
        bail!(
            "no `#[Splice]` items in {}: none of its {} object member(s) has a \
             `.rspl.<begin>.<end>` section, so there is nothing to patch and the output \
             would be an unchanged copy of the target. Check that this is the rlib of the \
             replacement crate (`cargo build --release` in that crate leaves it at \
             `target/release/lib<crate>.rlib`) and that its `#[Splice]` items are not \
             behind a `#[cfg]` that is off",
            rlib_path.display(),
            objs.len()
        );
    }

    // Two splices claiming overlapping ranges cannot both survive: each patch
    // NOP-fills the whole of its own region, so whichever is written last erases
    // part of the other's code. Nothing downstream would notice, and the result
    // depends on the order the rlib's sections happened to be visited in, so
    // refuse rather than emit a silently corrupt binary. Checked before anything
    // is written. Sorting also makes the report below independent of that order.
    patches.sort_by_key(|p| (p.begin, p.end));
    for pair in patches.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if b.begin < a.end {
            bail!(
                "splices {:#x}..{:#x} and {:#x}..{:#x} overlap; each one NOP-fills its \
                 whole region, so they would overwrite each other",
                a.begin,
                a.end,
                b.begin,
                b.end
            );
        }
    }

    // Every region was translated to a file offset by `link_objects`, before
    // anything was resolved; appending the injected segment only grows the
    // image, so those offsets stay valid across the injection.
    if !blob.is_empty() {
        binary.inject_segment(base, &blob)?;
    }
    // Spliced code has no indirect-branch landing pads, so a BTI- or
    // IBT-marked target would fault on the first indirect call into it.
    if has_code {
        binary.drop_branch_target_marking()?;
    }

    let mut applied = Vec::new();
    for patch in patches {
        let region = (patch.end - patch.begin) as usize;
        binary.patch_bytes(patch.offset, region, &patch.code)?;
        applied.push(Applied {
            begin: patch.begin,
            end: patch.end,
            code_len: patch.code.len(),
            trampoline: patch.trampoline,
        });
    }
    // The relocation tables are the target's own bytes, like the regions
    // above, so their file offsets are just as stable across the injection.
    let (endian, word) = (binary.endian(), if binary.is_64() { 8 } else { 4 });
    for Retarget { addend_off, addend } in retargets {
        let mut field = [0u8; 8];
        endian.write_uint(&mut field, 0, word, addend);
        binary.patch_bytes(addend_off, word, &field[..word])?;
    }
    Ok(applied)
}

/// A section, identified across the whole archive: `(member, section index)`.
///
/// Section and symbol indices are per object member, so nothing below can key
/// on them alone -- the closure, the layout and the relocation passes all span
/// every member of the rlib at once.
type SecId = (usize, usize);

/// A symbol, identified across the whole archive: `(member, symbol index)`.
type SymId = (usize, usize);

/// A sparse table keyed by a [`SecId`] or [`SymId`], indexed rather than
/// hashed.
///
/// Both of those ids are an array subscript twice over: a member of the archive,
/// and that member's own dense numbering of its sections or symbols. Keying a
/// `HashMap` on one means hashing a pair of `usize`s with SipHash, and the
/// linker's hottest tables are read far more often than they are written --
/// `secs` once per section the closure reaches *and* once per relocation
/// applied, `syms` several times per relocation, `sec_va` and `got` once per
/// relocation each. On a crate of a few thousand `#[Splice]`s that hashing cost
/// more than everything the linker does with what it finds there.
///
/// A row per member, sized to that member's count, turns every one of those
/// reads into two bounds-checked loads. The rows stay `Option`, because the
/// tables are sparse by design: of the tens of thousands of sections rustc puts
/// a crate in, only the splices and what they transitively reference are ever
/// entered (see [`read_sec`]).
struct IdTable<T> {
    rows: Vec<Vec<Option<T>>>,
}

impl<T> IdTable<T> {
    /// An empty table with a row per member, each as long as `lens` says that
    /// member's numbering is.
    fn new(lens: &[usize]) -> Self {
        IdTable {
            rows: lens.iter().map(|&n| (0..n).map(|_| None).collect()).collect(),
        }
    }

    fn get(&self, id: (usize, usize)) -> Option<&T> {
        self.rows.get(id.0)?.get(id.1)?.as_ref()
    }

    fn get_mut(&mut self, id: (usize, usize)) -> Option<&mut T> {
        self.rows.get_mut(id.0)?.get_mut(id.1)?.as_mut()
    }

    /// Record `value` for `id`, replacing whatever was there.
    ///
    /// An id outside the table is a bug rather than a missing entry: the rows
    /// are sized from the members' own section and symbol counts, so an index
    /// past the end is one the object never had. It is reported here, where the
    /// index that is wrong is still in hand.
    fn insert(&mut self, id: (usize, usize), value: T) -> Result<()> {
        let slot = self
            .rows
            .get_mut(id.0)
            .and_then(|row| row.get_mut(id.1))
            .ok_or_else(|| {
                anyhow!(
                    "archive member {} has no index {} to record (the rlib's symbol \
                     table names one its section or symbol table does not hold)",
                    id.0,
                    id.1
                )
            })?;
        *slot = Some(value);
        Ok(())
    }

    /// Every entry, in id order.
    fn iter(&self) -> impl Iterator<Item = ((usize, usize), &T)> {
        self.rows.iter().enumerate().flat_map(|(mi, row)| {
            row.iter()
                .enumerate()
                .filter_map(move |(i, slot)| slot.as_ref().map(|v| ((mi, i), v)))
        })
    }
}

/// Indexing an [`IdTable`], for the reads whose entry is there by construction
/// -- a relocation's symbol, or a splice section's own metadata. Panics on a
/// missing one, as indexing a `HashMap` does.
impl<T> std::ops::Index<(usize, usize)> for IdTable<T> {
    type Output = T;

    fn index(&self, id: (usize, usize)) -> &T {
        self.get(id)
            .unwrap_or_else(|| panic!("no entry for {id:?} in the linker's index"))
    }
}

/// What we may need to know about a section to inject or patch it.
///
/// Only the metadata is read for every section of every object member. The
/// contents -- `bytes` and `relocs` -- are what the linker is expensive about,
/// so they stay empty until the closure in [`link_objects`] reaches the
/// section. See [`extract_relocs`].
///
/// The section's name is not here. Nothing after the splice scan reads one
/// except to report an error, and decoding it for every section the closure
/// reaches -- a string-table read and a UTF-8 check apiece, for tens of
/// thousands of helpers and constants in a crate of a few thousand splices --
/// was a measurable share of the closure. See [`sec_name`].
struct Sec<'d> {
    align: u64,
    writable: bool,
    /// Whether the section is a thread-local template (`SHF_TLS`: `.tdata`,
    /// `.tbss`). See [`link_objects`] for why one is refused.
    tls: bool,
    /// Whether the section holds machine code (`SHF_EXECINSTR`). A `#[Splice]`
    /// on a `fn` lands in an executable section, one on a `static` does not,
    /// and the two cannot be patched the same way. See [`link_objects`].
    code: bool,
    /// The section's contents; empty until the closure reaches the section.
    ///
    /// Borrowed from the mapped archive: the bytes are copied into the injected
    /// blob anyway, so an owned copy per reached section was one allocation and
    /// one memcpy that nothing read in between.
    bytes: &'d [u8],
    /// The section's relocations, as a range of the one [`Rel`] list the link
    /// keeps (see [`link_objects`]); empty until the closure reaches the
    /// section. Every section had a `Vec` of its own, which was an allocation
    /// or three per section reached, for two or three relocations each.
    relocs: std::ops::Range<usize>,
    /// Whether any of `relocs` is a GOT-style reference, noted while they are
    /// read so the GOT layout does not have to walk them all again to find
    /// out. Almost always false.
    has_got: bool,
    /// `Some((begin, end))` for a pinned `.rspl.*` section.
    splice: Option<(u64, u64)>,
}

/// Owned copy of a relocation.
struct Rel {
    offset: u64,
    r_type: RelocationType,
    sym: SymId,
    addend: i64,
    /// True for REL relocations (ARM, MIPS o32) whose addend is stored in the
    /// instruction field rather than carried explicitly.
    has_implicit: bool,
}

/// The parts of a symbol we need to resolve a relocation.
struct SymInfo<'d> {
    name: &'d str,
    /// Section the symbol is defined in, if any. Not necessarily in the member
    /// the symbol itself belongs to: an undefined reference that another member
    /// of the rlib defines is recorded here as pointing at that definition, so
    /// everything downstream treats it like a local one.
    section: Option<SecId>,
    /// Value (offset within its section, or absolute value).
    value: u64,
    undefined: bool,
    /// What the symbol's `st_shndx` actually named, for the symbols that are
    /// neither defined in a section of this archive nor undefined.
    ///
    /// Only `SHN_ABS` carries a value a reference can be resolved against. The
    /// others reach [`SymInfo`] with a `st_value` that is not an address and no
    /// section to make one out of, and are refused rather than used: see the
    /// `resolve` closure in [`link_objects`].
    place: object::SymbolSection,
}

/// Whether a section is still writable once the target is running, and so
/// cannot live in the injected segment (which is mapped read-only + executable).
///
/// `SHF_WRITE` alone is not the answer. RELRO sections (`.data.rel.ro*`) carry
/// *immutable* data that merely contains pointers: they are writable only for as
/// long as the dynamic linker needs to relocate them, and are mapped read-only
/// before any user code runs. `resplice` resolves those relocations statically,
/// so by the time the target executes there is nothing left to write — they are
/// read-only data and belong in the injected segment like any other `.rodata`.
///
/// rustc puts an immutable `static` holding a reference (`static NAMES: [&T; 2]`)
/// there, as well as the `core::panic::Location` records behind a bounds check,
/// so rejecting them would turn ordinary Rust into an error.
fn is_runtime_writable<'a, S: ObjectSection<'a>>(section: &S) -> bool {
    match section.kind() {
        SectionKind::Data | SectionKind::UninitializedData => !matches!(
            section.name(),
            Ok(n) if n == ".data.rel.ro" || n.starts_with(".data.rel.ro.")
        ),
        _ => false,
    }
}

/// What `#[Splice]` names the section it emits a function into, ahead of the
/// `<begin>.<end>` range.
const SPLICE_PREFIX: &[u8] = b".rspl.";

/// The sections of one member whose name starts with [`SPLICE_PREFIX`], as far
/// as the raw section table can tell.
///
/// Every section of every member is looked at to find the splices, and a crate
/// that reimplements a few thousand functions has tens of thousands of them:
/// rustc gives each helper and each constant a section of its own, and each of
/// those a relocation section. Asking `object` for each one's name is a string
/// table read per section -- bounds checks, a scan for the terminator, the
/// format dispatch around it -- to compare six bytes, and that walk cost more
/// than reading the splices it found.
///
/// For an ELF member the section headers and `.shstrtab` are read as they lie
/// in the file instead: one six-byte comparison at each header's `sh_name`.
/// That is a prefilter, not the decision: the caller decodes each candidate's
/// name in full and parses the range out of it, so this only has to return a
/// superset of the sections whose name starts with the prefix, which a plain
/// comparison on the same bytes is. A member in another format keeps the
/// generic walk.
fn splice_candidates(obj: &object::File) -> Vec<object::SectionIndex> {
    fn in_elf<Elf: FileHeader>(file: &ElfFile<Elf>) -> Option<Vec<object::SectionIndex>> {
        let endian = file.endian();
        let data = file.data();
        let sections = file.elf_section_table();
        let shstrtab = file.elf_header().shstrndx(endian, data).ok()?;
        let names = sections
            .section(object::SectionIndex(shstrtab as usize))
            .ok()?
            .data(endian, data)
            .ok()?;
        Some(
            sections
                .enumerate()
                // The null section, which `sections()` leaves out too.
                .skip(1)
                .filter(|(_, header)| {
                    let at = header.sh_name(endian) as usize;
                    names.get(at..at + SPLICE_PREFIX.len()) == Some(SPLICE_PREFIX)
                })
                .map(|(index, _)| index)
                .collect(),
        )
    }

    let raw = match obj {
        object::File::Elf32(file) => in_elf(file),
        object::File::Elf64(file) => in_elf(file),
        _ => None,
    };
    raw.unwrap_or_else(|| {
        obj.sections()
            .filter(|s| matches!(s.name_bytes(), Ok(n) if n.starts_with(SPLICE_PREFIX)))
            .map(|s| s.index())
            .collect()
    })
}

/// Parse a `.rspl.<begin>.<end>` section name into its `(begin, end)` range.
///
/// `end <= begin` is refused. `#[Splice]` already rejects such a range at
/// compile time, but the name is read back out of an arbitrary rlib file, and
/// `end - begin` is used as a region *length* throughout: an unsigned underflow
/// there yields a region spanning most of the address space, which slips past
/// `patch_bytes`' bounds check by overflowing it.
fn splice_range(name: &str) -> Result<Option<(u64, u64)>> {
    let Some(rest) = name.strip_prefix(".rspl.") else {
        return Ok(None);
    };
    let parsed = rest.split_once('.').and_then(|(b, e)| {
        Some((
            u64::from_str_radix(b, 16).ok()?,
            u64::from_str_radix(e, 16).ok()?,
        ))
    });
    let Some((begin, end)) = parsed else {
        bail!("splice section {name:?} does not name a `.rspl.<begin>.<end>` range");
    };
    if end <= begin {
        bail!(
            "splice section {name:?} has an empty or reversed range \
             ({begin:#x}..{end:#x}); `end` must be past `begin`"
        );
    }
    Ok(Some((begin, end)))
}

/// Refuse a `.rspl.*` section that carries more than one `#[Splice]` item.
///
/// `#[Splice]` encodes the range into the section name, so two items written
/// with the *same* `begin`/`end` -- a copy-pasted attribute whose body was
/// changed but whose addresses were not -- ask for the same section. When rustc
/// puts them in one codegen unit it merges the two, appending the second item's
/// bytes to the first, and nothing downstream can tell the result apart from a
/// single splice twice the size: the concatenation is patched over
/// `[begin, end)` (or trampolined to, if it no longer fits), so the target runs
/// the first item with the second sitting dead behind it, reported as one
/// successful splice.
///
/// Two such items in *different* codegen units land in different members and
/// are caught as overlapping patches instead. This is the same mistake when
/// they share a member, where the merge leaves only one section to look at and
/// only the member's symbol table still records that there were two.
///
/// The symbols are walked once per member that carries a splice at all, which
/// is a member the linker has to read anyway; members with no splice section
/// are not touched.
///
/// `splices` flags this member's splice sections by section index, and the
/// count of items landing in each goes into an array indexed the same way.
/// The walk sees every symbol the member has -- 70k of them for a crate of a
/// few thousand splices -- so it reads no symbol's *name* until a count says
/// there is a collision to report: collecting the owners as a map of name
/// vectors cost a hash and a heap allocation per splice to discover that
/// almost every one of them holds the single item it should.
fn check_one_item_per_splice(obj: &object::File, splices: &[bool]) -> Result<()> {
    let mut owners = vec![0u32; splices.len()];
    for sym in obj.symbols() {
        // One global definition per `#[Splice]` item: the macro adds
        // `no_mangle`, and the local symbols sharing the section (its section
        // symbol, a `$x`/`$d` mapping symbol) say nothing about how many items
        // landed there.
        if sym.is_undefined() || !sym.is_global() {
            continue;
        }
        let Some(si) = sym.section_index() else {
            continue;
        };
        if !splices.get(si.0).copied().unwrap_or(false) {
            continue;
        }
        // All this asks is whether the symbol is named at all, which does not
        // need the name decoded.
        if !matches!(sym.name_bytes(), Ok(n) if !n.is_empty()) {
            continue;
        }
        owners[si.0] += 1;
    }

    // The lowest-numbered collision, and its items named in sorted order, so
    // the diagnostic does not depend on the symbol table's order.
    let Some(si) = owners.iter().position(|&n| n > 1) else {
        return Ok(());
    };
    let mut names: Vec<&str> = obj
        .symbols()
        .filter(|sym| !sym.is_undefined() && sym.is_global())
        .filter(|sym| sym.section_index().is_some_and(|i| i.0 == si))
        .filter_map(|sym| sym.name().ok())
        .filter(|name| !name.is_empty())
        .collect();
    names.sort_unstable();

    let sec_name = obj
        .section_by_index(object::SectionIndex(si))
        .ok()
        .and_then(|s| s.name().map(str::to_owned).ok())
        .unwrap_or_default();
    // Already parsed by `read_sec` before this runs, so the fallback is only
    // for the name the section header turned out not to have.
    let range = match splice_range(&sec_name) {
        Ok(Some((begin, end))) => format!("{begin:#x}..{end:#x}"),
        _ => sec_name.clone(),
    };
    bail!(
        "{} `#[Splice]` items ({}) all claim the range {range}; they share the \
         section {sec_name:?}, which rustc merged into one, so their bytes would be \
         spliced over that range end to end and only the first would ever run. Give \
         each item the range it is replacing.",
        names.len(),
        names.join(", "),
    )
}

/// Refuse a `fn` splice of a 32-bit ARM member that was compiled as Thumb
/// (T32) code. `splices` flags the member's splice sections by section index.
///
/// Everything resplice writes on 32-bit ARM is A32: the NOP it fills the rest
/// of `[begin, end)` with, the trampoline it reaches an oversized splice by,
/// and the relocations it resolves. A Thumb splice got past all three only
/// when it was a leaf small enough to fit its range, and was then written
/// over whatever the range held. Over an A32 function -- the only kind a
/// range that passed the 4-byte alignment check reliably is -- the target
/// calls it in A32 state and runs the Thumb bytes as A32 instructions: the
/// splice was reported as applied and the function returned the wrong value.
/// Anything larger or less self-contained was refused instead, as an
/// "unsupported arm relocation type 10" that named no cause.
///
/// What marks the code is the same as in a linked image (see
/// `Binary::thumb_code_at`): the item's own symbol, a function whose address
/// has bit 0 set, or a `$t` mapping symbol in its section. A `static` has
/// neither.
fn check_no_thumb_splice(obj: &object::File, splices: &[bool]) -> Result<()> {
    for sym in obj.symbols() {
        let Some(si) = sym.section_index() else {
            continue;
        };
        if !splices.get(si.0).copied().unwrap_or(false) {
            continue;
        }
        let thumb = match sym.kind() {
            object::SymbolKind::Text => sym.address() & 1 != 0,
            _ => matches!(
                sym.name_bytes(),
                Ok([b'$', b't', rest @ ..]) if rest.first().is_none_or(|&b| b == b'.')
            ),
        };
        if !thumb {
            continue;
        }
        let range = obj
            .section_by_index(si)
            .ok()
            .and_then(|s| s.name().ok().map(str::to_owned))
            .and_then(|name| splice_range(&name).ok().flatten())
            .map_or_else(String::new, |(begin, end)| format!(" {begin:#x}..{end:#x}"));
        bail!(
            "splice{range} was compiled as Thumb (T32) code, which resplice cannot \
             splice: on 32-bit ARM it writes A32 code only -- its NOP fill and its \
             trampoline are A32 instructions, and it resolves none of the Thumb \
             relocations. A splice has to be in the instruction set of the function \
             it replaces, because the target's calls enter it in that state. To \
             replace an A32 function (4-byte instructions throughout its \
             disassembly), build the replacement crate for an `arm*` triple rather \
             than a `thumb*` one (`armv7-unknown-linux-gnueabihf`, not \
             `thumbv7neon-unknown-linux-gnueabihf`), or put \
             `#[instruction_set(arm::a32)]` on the `#[Splice]` where the triple \
             allows it. A Thumb function cannot be replaced"
        );
    }
    Ok(())
}

/// Whether a 32-bit ARM member was compiled for a CPU that has no
/// `blx <label>`: ARMv4T (an ARM7TDMI, say) or older, going by the
/// `Tag_CPU_arch` build attribute every ARM object carries. A member without
/// the attribute is taken to have it, as every CPU since ARMv5T does.
///
/// Only consulted for a call that needs the instruction, so the attributes of
/// nearly every member are never read.
fn arm_lacks_blx(obj: &object::File) -> bool {
    /// `Tag_CPU_arch`, and the last of its values without `blx`: 0 is
    /// pre-v4, 1 is v4, 2 is v4T, 3 is v5T.
    const TAG_CPU_ARCH: u64 = 6;
    const V4T: u64 = 2;

    let object::File::Elf32(file) = obj else {
        return false;
    };
    let (endian, data) = (file.endian(), file.data());
    let arch = file
        .elf_section_table()
        .iter()
        .filter(|header| header.sh_type(endian) == object::elf::SHT_ARM_ATTRIBUTES)
        .filter_map(|header| header.attributes(endian, data).ok()?.subsections().ok())
        .flat_map(|subsections| subsections.flatten())
        .filter(|subsection| subsection.vendor() == b"aeabi")
        .flat_map(|subsection| subsection.subsubsections().flatten())
        .filter(|scope| scope.tag() == object::elf::Tag_File)
        .find_map(|file_scope| {
            let mut attrs = file_scope.attributes();
            while let Ok(Some(tag)) = attrs.read_tag() {
                match tag {
                    TAG_CPU_ARCH => return attrs.read_integer().ok(),
                    // The value of every other tag is skipped by its type:
                    // a string for the CPU names and conformance, a number
                    // and a string for compatibility, and beyond those a
                    // string for an odd tag and a number for an even one.
                    4 | 5 | 65 | 67 => attrs.read_string().ok().map(drop)?,
                    32 => {
                        attrs.read_integer().ok()?;
                        attrs.read_string().ok().map(drop)?
                    }
                    tag if tag > 32 && tag % 2 == 1 => attrs.read_string().ok().map(drop)?,
                    _ => attrs.read_integer().ok().map(drop)?,
                }
            }
            None
        });
    arch.is_some_and(|arch| arch <= V4T)
}

/// The refusal of an rlib whose members are `kind` objects rather than ELF:
/// the replacement crate was compiled for a `platform` target, not for the
/// one the binary being patched runs on.
///
/// More than the container differs. A Windows build follows the Win64 calling
/// convention and an Apple one Apple's, so even a splice whose bytes could be
/// copied over unchanged would take its arguments from the wrong registers.
fn foreign_object(kind: &str, platform: &str, target: &Binary) -> anyhow::Error {
    let triple = match (target.architecture(), target.endian()) {
        (Architecture::X86_64, _) => "x86_64-unknown-linux-gnu",
        (Architecture::X86, _) => "i686-unknown-linux-gnu",
        (Architecture::Arm64, _) => "aarch64-unknown-linux-gnu",
        (Architecture::Arm, _) => "armv7-unknown-linux-gnueabihf",
        (Architecture::Mips, Endian::Big) => "mips-unknown-linux-gnu",
        (Architecture::Mips, Endian::Little) => "mipsel-unknown-linux-gnu",
        (Architecture::Mips64, Endian::Big) => "mips64-unknown-linux-gnuabi64",
        (Architecture::Mips64, Endian::Little) => "mips64el-unknown-linux-gnuabi64",
    };
    anyhow!(
        "the rlib holds {kind} objects, not ELF: the replacement crate was compiled for \
         a {platform} target, but the binary being patched is an ELF file for {}. Its code \
         follows that platform's object format and calling convention, not the \
         target's, so it cannot be spliced in. Build the replacement crate for the \
         target's own triple -- for a Linux target, `cargo build --release --target \
         {triple}` (or `cross build`, as the README describes) -- and pass \
         `target/{triple}/release/lib<crate>.rlib`",
        arch::describe(target.architecture(), target.endian()),
    )
}

/// Verify that an rlib object member targets the same architecture and byte
/// order as the binary being patched (the architecture implies the pointer
/// width). Splicing wrong-arch machine code in would silently corrupt the
/// target, so this is a hard gate.
fn verify_arch(obj: &object::File, target: &Binary) -> Result<()> {
    use object::Architecture as OA;
    // Checked before the architecture, which a COFF or Mach-O object can share
    // with the target: an x86-64 Windows build passed that gate, and its code
    // -- compiled to the Win64 calling convention -- was patched in as if it
    // were the System V code the target's callers expect.
    match obj.format() {
        object::BinaryFormat::Elf => {}
        object::BinaryFormat::Coff | object::BinaryFormat::Pe => {
            return Err(foreign_object("COFF", "Windows", target));
        }
        object::BinaryFormat::MachO => return Err(foreign_object("Mach-O", "Apple", target)),
        other => return Err(foreign_object(&format!("{other:?}"), "non-ELF", target)),
    }
    let obj_arch = match obj.architecture() {
        OA::I386 => Architecture::X86,
        OA::X86_64 => Architecture::X86_64,
        OA::Arm => Architecture::Arm,
        OA::Aarch64 => Architecture::Arm64,
        OA::Mips => Architecture::Mips,
        OA::Mips64 => Architecture::Mips64,
        other => bail!("rlib has unsupported architecture {other:?}"),
    };
    let obj_endian = match obj.endianness() {
        object::Endianness::Little => Endian::Little,
        object::Endianness::Big => Endian::Big,
    };

    if obj_arch != target.architecture() || obj_endian != target.endian() {
        bail!(
            "rlib is {} but target is {}",
            arch::describe(obj_arch, obj_endian),
            arch::describe(target.architecture(), target.endian()),
        );
    }
    Ok(())
}

/// [`build_exports`], memoized in `cache`.
///
/// The index is built at most once, and only when something actually needs it:
/// an rlib whose splices leave no reference undefined in their own member --
/// every single-member rlib, and any crate whose codegen units rustc could
/// inline across -- never asks, and walking every member's symbol table is not
/// free.
fn exports_for<'d, 'c>(
    objs: &[object::File<'d>],
    cache: &'c mut Option<HashMap<&'d str, Def>>,
) -> &'c HashMap<&'d str, Def> {
    cache.get_or_insert_with(|| {
        if objs.len() < 2 {
            // One member has nothing to resolve across members.
            HashMap::new()
        } else {
            build_exports(objs)
        }
    })
}

/// Index every symbol the rlib's members *define*, by name.
///
/// A splice that calls a helper or reads a `static` living in another codegen
/// unit references it as an **undefined** symbol in its own object member; the
/// definition exists only in the member that got that module. Resolving such a
/// reference needs an index across the whole archive -- what a real linker
/// takes from the archive's own symbol table.
///
/// Only global definitions can be referenced from another member, so local ones
/// are left out; their names are not unique across members anyway. Between two
/// definitions of a name a strong one wins over a weak one, as in a static
/// link, and between two of equal strength the earlier member keeps it.
fn build_exports<'d>(objs: &[object::File<'d>]) -> HashMap<&'d str, Def> {
    use std::collections::hash_map::Entry;

    let mut defs: HashMap<&'d str, Def> = HashMap::new();
    for (mi, obj) in objs.iter().enumerate() {
        for sym in obj.symbols() {
            if sym.is_undefined() || !sym.is_global() {
                continue;
            }
            let (Some(si), Ok(name)) = (sym.section_index(), sym.name()) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            let def = Def {
                sec: (mi, si.0),
                value: sym.address(),
                weak: sym.is_weak(),
            };
            match defs.entry(name) {
                Entry::Vacant(slot) => {
                    slot.insert(def);
                }
                Entry::Occupied(mut slot) if slot.get().weak && !def.weak => {
                    slot.insert(def);
                }
                Entry::Occupied(_) => {}
            }
        }
    }
    defs
}

/// One definition in the index [`build_exports`] returns.
///
/// `weak` is only read while the index is being built, but it stays in the
/// entry rather than being projected away afterwards: the index holds a row
/// per global definition in the whole rlib -- 8000 of them for a crate of as
/// many splices, against the handful of names a link looks up in it -- and
/// rebuilding the map to narrow its value cost a second hash and insert of
/// every one of those names.
#[derive(Clone, Copy)]
struct Def {
    sec: SecId,
    value: u64,
    weak: bool,
}

/// Read one section's header into a [`Sec`].
///
/// Called for the sections the closure in [`link_objects`] reaches, and not for
/// the whole archive: a crate that reimplements a few thousand functions has
/// rustc put every helper and every constant in a section of its own, in
/// whichever codegen unit got it, and only a handful of those are reachable
/// from a splice.
///
/// Reached, not scanned: every `.rspl.*` section is entered by the splice
/// scan before the closure starts (or refused by it, for a malformed name), so
/// a section first met here is never a splice and its name is not looked at.
fn read_sec<'d>(objs: &[object::File<'d>], id: SecId) -> Result<Sec<'d>> {
    let (mi, si) = id;
    let section = objs[mi]
        .section_by_index(object::SectionIndex(si))
        .map_err(|e| anyhow!("bad section index {si} in archive member {mi}: {e}"))?;
    Ok(sec_header(&section, None))
}

/// [`read_sec`] for a section the caller already has in hand, which the splice
/// scan in [`link_objects`] does: it is walking the member's sections to find
/// them, so looking each match back up by index read the header twice.
fn sec_header<'d, S: ObjectSection<'d>>(section: &S, splice: Option<(u64, u64)>) -> Sec<'d> {
    Sec {
        splice,
        align: section.align().max(1),
        writable: is_runtime_writable(section),
        tls: matches!(section.kind(), SectionKind::Tls | SectionKind::UninitializedTls),
        code: matches!(section.kind(), SectionKind::Text),
        bytes: &[],
        relocs: 0..0,
        has_got: false,
    }
}

/// The name of section `id`, for a diagnostic.
///
/// Read from the archive on demand rather than kept in [`Sec`]: see there. A
/// section whose name cannot be read is reported as having none, as it would
/// have been recorded.
fn sec_name<'d>(objs: &[object::File<'d>], id: SecId) -> &'d str {
    objs[id.0]
        .section_by_index(object::SectionIndex(id.1))
        .and_then(|s| s.name())
        .unwrap_or("")
}

/// Read the relocations of one section, recording every symbol they reference
/// in `syms`.
///
/// Called for the sections the closure in [`link_objects`] actually reaches,
/// rather than for the whole object, because the bulk of an rlib's relocations
/// belong to sections no splice can reach. A `cargo build` compiles with debug
/// info, and the resulting `.debug_info`, `.debug_ranges`, `.debug_loc` and
/// `.eh_frame` carry tens of thousands of relocations apiece -- for a crate of
/// 2000 splices, 98k of the object's 110k relocations were debug info. Reading
/// those, and interning the name of every symbol they mention, was the single
/// most expensive thing linking did.
///
/// The relocations are appended to `rels`, and the range of it they occupy is
/// returned with whether any of them is a GOT-style reference.
fn extract_relocs<'d>(
    objs: &[object::File<'d>],
    arch: Architecture,
    id: SecId,
    rels: &mut Vec<Rel>,
    syms: &mut IdTable<SymInfo<'d>>,
    exports: &mut Option<HashMap<&'d str, Def>>,
    referenced: &mut Vec<SecId>,
) -> Result<(std::ops::Range<usize>, bool)> {
    referenced.clear();
    let (mi, index) = id;
    let obj = &objs[mi];
    let name = || sec_name(objs, id);
    let section = obj
        .section_by_index(object::SectionIndex(index))
        .map_err(|e| anyhow!("bad section index {index} ({}): {e}", name()))?;

    let start = rels.len();
    let mut has_got = false;
    for (offset, reloc) in section.relocations() {
        let r_type = match reloc.flags() {
            RelocationFlags::Elf { r_type } => r_type,
            _ => return Err(anyhow!("non-ELF relocation in {}", name())),
        };
        let sym = match reloc.target() {
            RelocationTarget::Symbol(i) => i,
            other => {
                return Err(anyhow!(
                    "unsupported relocation target {other:?} in {}",
                    name()
                ))
            }
        };
        has_got |= arch::needs_got(arch, r_type);
        rels.push(Rel {
            offset,
            r_type,
            sym: (mi, sym.0),
            addend: reloc.addend(),
            has_implicit: reloc.has_implicit_addend(),
        });

        // Record the referenced symbol.
        if syms.get((mi, sym.0)).is_none() {
            let s = obj
                .symbol_by_index(sym)
                .map_err(|e| anyhow!("bad symbol index {} in {}: {e}", sym.0, name()))?;
            let sym_name = s.name().unwrap_or("");
            let mut section = s.section_index().map(|i| (mi, i.0));
            let mut value = s.address();
            let mut undefined = s.is_undefined();

            // An undefined reference may still be satisfied inside the rlib,
            // by the member that got the module holding the definition. Bind
            // it to that section so the closure pulls it in and injects it,
            // exactly as if it had been defined here; only what the archive
            // cannot supply is left to the target's own symbols.
            if undefined {
                if let Some(def) = exports_for(objs, exports).get(sym_name) {
                    section = Some(def.sec);
                    value = def.value;
                    undefined = false;
                }
            }

            // The section this reference reaches, for the closure to pull in.
            // Reported from here, where the symbol is being recorded for the
            // first time, rather than re-read per relocation afterwards: a
            // symbol's section does not change, so every later reference to
            // it names a section the closure has already taken, and a section
            // is referenced several times over -- ten relocations per distinct
            // symbol in a crate of a few thousand splices, each of which cost
            // a lookup in `syms` and another in the closure's seen-set to
            // learn nothing new.
            if let Some(secj) = section {
                referenced.push(secj);
            }

            syms.insert(
                (mi, sym.0),
                SymInfo {
                    name: sym_name,
                    section,
                    value,
                    undefined,
                    place: s.section(),
                },
            )?;
        }
    }
    Ok((start..rels.len(), has_got))
}

/// The paired `R_MIPS_LO16` addend for an `R_MIPS_HI16`, read from the original
/// section bytes (the low half of the first matching-symbol LO16 instruction).
/// `relocs` are the section's own relocations.
fn find_pair_lo(
    arch: Architecture,
    sec: &Sec,
    relocs: &[Rel],
    sym: SymId,
    endian: Endian,
) -> Option<i64> {
    relocs
        .iter()
        .find(|r| {
            arch::is_mips_lo16(arch, r.r_type)
                && r.sym == sym
                // The instruction is read straight out of the section, so an
                // offset that does not hold a whole instruction is no pair.
                && r.offset.saturating_add(4) <= sec.bytes.len() as u64
        })
        .map(|r| arch::mips_lo16_addend(endian, sec.bytes, r.offset as usize))
}

/// Refusal for a reference that can only be expressed as an absolute address,
/// against a target the loader will map somewhere else (see
/// [`Binary::is_position_independent`]).
///
/// `what` names the field holding the address and `remedy` says how to get rid
/// of it, both of which depend on how the reference ended up absolute.
fn absolute_in_pie(what: &str, remedy: &str) -> anyhow::Error {
    anyhow!(
        "the target is position-independent (ET_DYN), so the loader maps it at a \
         base chosen at run time, but {what} -- a link-time offset that nothing \
         relocates once the image is loaded, because resplice adds no dynamic \
         relocations. The patched binary would use it as an address and read from \
         (or jump into) the bottom of its address space, so this is refused \
         rather than reported as a successful splice. PC-relative references are \
         unaffected and need nothing: calls, jumps, trampolines and the \
         `adrp`/`lea` form of a data reference all keep working wherever the \
         image lands. Splice a target linked at fixed addresses (`cc -no-pie`), \
         or {remedy}"
    )
}

/// The remedy [`absolute_in_pie`] gives for an address held by code rather
/// than by a `static`.
///
/// rustc's own code forms every address PC-relatively, so one of these is
/// either written by hand -- a literal-pool load (`ldr x9, =sym`) or a
/// `movz`/`movk` sequence in a `naked_asm!` -- or the work of a relocation or
/// code model that tells rustc absolute addresses are fine. The advice for a
/// `static` (look for the reference or `&str` it stores) fits neither: there
/// is no such `static` to find.
const CODE_ADDRESS_REMEDY: &str = "form the address PC-relatively: this one is held \
     by code, not by a `static`. Hand-written assembly puts one there with a \
     literal-pool load (`ldr xN, =sym`), a `.quad sym`, or a `movz`/`movk` sequence \
     over `:abs_g*:` on aarch64, and with `mov reg, offset sym` or `movabs` on \
     x86-64 -- write `adrp xN, sym` and `add xN, xN, :lo12:sym`, or \
     `lea reg, [rip + sym]`, instead. Compiled Rust only does when the crate is \
     built with `-C relocation-model=static` or `-C code-model=large`, so build \
     without them";

/// Refusal for a splice over a word the dynamic loader writes at startup (see
/// [`Binary::loader_slots`]), which would undo that part of the patch before
/// the program runs.
///
/// The one thing a splice can usefully put in such a word is what the loader
/// was going to compute for it anyway. A relative relocation makes the word
/// the load base plus a link-time address, which is how a position-independent
/// target stores a pointer -- so a `static` splice that stores a pointer there
/// (an [`arch::pointer_reloc`] of its own, at exactly that word) keeps the
/// target's relocation and has it produce the new address instead: the word is
/// given the link-time address, and so is the relocation's addend when it
/// carries one ([`Retarget`]). That is what lets a table of strings or handlers
/// in a PIE be replaced by one of the same shape, and it needs no dynamic
/// relocation the target did not already have.
///
/// Everything else is refused: plain bytes over a relocated word, a word bound
/// to a symbol at load time, and any relocated word under a code splice.
fn loader_overwrites(
    (begin, end): (u64, u64),
    code: bool,
    slot: &LoaderSlot,
    word: u64,
    retargetable: bool,
) -> anyhow::Error {
    let (at, slot_end) = (slot.addr, slot.addr.saturating_add(word));
    let kind = if code { "code" } else { "data" };
    let (does, relative) = match slot.fill {
        LoaderFill::BasePlusAddend { .. } => (
            "an `R_*_RELATIVE` relocation, which stores the load base plus its own \
             addend there and ignores what the file holds",
            true,
        ),
        LoaderFill::BasePlusContents => (
            "a relative relocation, which adds the load base to whatever is there",
            true,
        ),
        LoaderFill::Other => (
            "a relocation resolved when the program is loaded, typically to the \
             address of a symbol",
            false,
        ),
    };
    // A word at either edge of the range leaves only one way round it.
    let narrow = format!(
        "leave the word to the target by {} (a range may be as narrow as one field)",
        match (at > begin, slot_end < end) {
            (true, true) => format!(
                "ending the splice at {at:#x}, or beginning one at {slot_end:#x}"
            ),
            (true, false) => format!("ending the splice at {at:#x}"),
            (false, _) => format!("beginning the splice at {slot_end:#x}"),
        }
    );
    let remedy = if code {
        "Check that `begin`/`end` are the address of code: a target relocates its \
         own instructions only when it was built without `-fPIC` (a text \
         relocation), and such code cannot be replaced by a splice"
            .to_string()
    } else if relative && retargetable {
        format!(
            "The target keeps a pointer in that word. To change where it points, \
             store a pointer there -- a reference, a function pointer, or the \
             address of an `extern` item of the target -- and resplice points the \
             target's relocation at it; otherwise {narrow}"
        )
    } else {
        format!("Splice around it: {narrow}")
    };
    anyhow!(
        "{kind} splice {begin:#x}..{end:#x} covers {at:#x}..{slot_end:#x}, which the \
         dynamic loader overwrites at startup: the target has {does}. Whatever the \
         splice writes there is gone before the program runs, so the patch would \
         be reported as applied and not take effect. {remedy}"
    )
}

/// Whether `section` is a lookup table LLVM built out of a `match`, rather than
/// data the source wrote.
///
/// SimplifyCFG turns a `match` whose arms only pick a value -- including a
/// loop over a constant table it can see all of -- into an indexed load from a
/// private `switch.table.<fn>` constant, which rustc's per-function sections
/// put in `.rodata..Lswitch.table.<fn>`, or in `.data.rel.ro..Lswitch.table.<fn>`
/// when the values it picks between are addresses. In a position-independent
/// target such a table is refused like any other `static` holding a pointer,
/// and the generic advice -- find the reference, `&str` or function pointer you
/// stored -- sent the user hunting for something no line of the crate wrote.
fn is_switch_table(section: &str) -> bool {
    section.contains(".Lswitch.table.")
}

/// The remedy [`absolute_in_pie`] gives for a reference out of a table
/// [`is_switch_table`] recognises.
///
/// `-C jump-tables=no` keeps LLVM from building lookup tables as well as jump
/// tables. On aarch64, a gcc shared library whose function was replaced by a
/// `match` that indexed a `repr(C)` table was refused for exactly this, and
/// linked and returned the right values once the crate was rebuilt with it.
const SWITCH_TABLE_REMEDY: &str = "keep LLVM from building this table: it is not \
     a `static` the crate wrote, but a lookup table of addresses LLVM made out of \
     a `match` (or a loop over a constant table it could see through) in the \
     function the section is named after. Build the replacement crate with \
     `RUSTFLAGS=\"-C jump-tables=no\"`, which stops LLVM turning a `match` into a \
     table, or have the arms compute a value rather than choose an address";

/// The `file:line:col` of the panic whose `core::panic::Location` `sec` is, or
/// `None` when `sec` does not have that record's shape.
///
/// A bounds check, an overflow check, an `unwrap`/`expect` or a `panic!` passes
/// the panic handler a `Location { file: &str, line: u32, col: u32 }`, which
/// rustc emits as an anonymous constant (`.data.rel.ro..Lanon.<hash>.<n>`): a
/// pointer to the file name, its length, then the line and the column. The
/// pointer makes it one more thing [`absolute_in_pie`] refuses in a
/// position-independent target, and the generic advice -- find the `static`
/// or `&str` you stored -- sent the user looking for something no line of the
/// crate wrote. A Rust target defines the panic entry points the splice calls,
/// so this record, not an unresolved symbol, is what stops such a splice.
///
/// Recognised by shape: a section exactly that size, with a single
/// relocation, at offset 0, into a section the closure reached that holds a
/// UTF-8 file name of the recorded length, and a non-zero line and column.
/// `relocs` are `sec`'s own relocations; `target` looks up the section a
/// symbol is defined in, if the closure reached it, and the symbol's value.
fn panic_location<'s>(
    name: &str,
    sec: &Sec,
    relocs: &[Rel],
    target: impl FnOnce(SymId) -> Option<(&'s Sec<'s>, u64)>,
    width: usize,
    endian: Endian,
) -> Option<String> {
    if !name.contains(".Lanon.") || sec.bytes.len() != 2 * width + 8 {
        return None;
    }
    let [r] = relocs else { return None };
    if r.offset != 0 {
        return None;
    }
    let (target, value) = target(r.sym)?;
    let addend = if r.has_implicit {
        endian.read_uint(sec.bytes, 0, width) as i64
    } else {
        r.addend
    };
    let start = usize::try_from((value as i64).checked_add(addend)?).ok()?;
    let len = endian.read_uint(sec.bytes, width, width);
    let line = endian.read_uint(sec.bytes, 2 * width, 4);
    let col = endian.read_uint(sec.bytes, 2 * width + 4, 4);
    if line == 0 || col == 0 {
        return None;
    }
    let end = start.checked_add(usize::try_from(len).ok()?)?;
    let file = std::str::from_utf8(target.bytes.get(start..end)?).ok()?;
    Some(format!("{file}:{line}:{col}"))
}

/// Whether `sec` is the vtable rustc emits for a `dyn Trait`, rather than data
/// the source wrote.
///
/// Every call through a `&dyn Trait` or `Box<dyn Trait>` that LLVM cannot
/// devirtualize loads the method out of one: an anonymous constant
/// (`.data.rel.ro..Lanon.<hash>.<n>`) laid out as `drop_in_place` (null for a
/// type without drop glue), the type's size and alignment, then one pointer
/// per method. The pointers make it one more thing [`absolute_in_pie`] refuses
/// in a position-independent target, and the generic advice -- find the
/// `static`, `&str` or function pointer you stored -- sent the user looking
/// for something no line of the crate wrote: on an aarch64 gcc shared library,
/// a splice that only picked between two `&dyn Op` locals was refused naming
/// nothing but `.data.rel.ro..Lanon...`.
///
/// Recognised by shape: a section of at least four whole words; size and
/// alignment words that nothing relocates, with a power-of-two alignment the
/// size is a multiple of; and every relocation a word-aligned one, outside
/// those two words, into code. A table of function pointers the crate wrote
/// has a relocation in every word, so it is not taken for one. `relocs` are
/// `sec`'s own relocations; `is_code` says whether a symbol is defined in an
/// executable section.
fn is_vtable(
    name: &str,
    sec: &Sec,
    relocs: &[Rel],
    is_code: impl Fn(SymId) -> bool,
    width: usize,
    endian: Endian,
) -> bool {
    let w = width as u64;
    let len = sec.bytes.len();
    if !name.contains(".Lanon.") || len < 4 * width || len % width != 0 || relocs.is_empty() {
        return false;
    }
    let size = endian.read_uint(sec.bytes, width, width);
    let align = endian.read_uint(sec.bytes, 2 * width, width);
    align.is_power_of_two()
        && size % align == 0
        && relocs.iter().all(|r| {
            r.offset % w == 0 && r.offset != w && r.offset != 2 * w && is_code(r.sym)
        })
}

/// The remedy [`absolute_in_pie`] gives for a reference out of a vtable
/// [`is_vtable`] recognises.
const VTABLE_REMEDY: &str = "keep `dyn Trait` calls out of the splice: the section \
     is not a `static` the crate wrote, but the vtable rustc emits for a `&dyn` or \
     `Box<dyn>` of some type, and it holds the addresses of that type's methods -- \
     the relocation names the one refused. Take the value as a generic parameter \
     (`impl Trait` or `<T: Trait>`), which calls the method directly, or put the \
     types in an `enum` and `match` on it";

/// The remedy [`absolute_in_pie`] gives for a reference out of the panic
/// location [`panic_location`] recognises, at `at`.
///
/// An unoptimized build records one for far more than a panic the source
/// wrote: it passes the caller's `Location` to every `#[track_caller]`
/// method it calls rather than inlines -- `get_unchecked` and
/// `unwrap_unchecked` among them -- whether or not anything can panic. A
/// debug build of a splice that already indexed with `get_unchecked` was
/// told to index with `get_unchecked`, and with `debug-assertions = false`
/// it still failed; only an optimized build drops the argument.
fn panic_location_remedy(at: &str) -> String {
    format!(
        "keep the panic at {at} out of the splice: the section is not a `static` the \
         crate wrote, but the `core::panic::Location` (file, line and column) rustc \
         records for a bounds check, an overflow check, an `unwrap`/`expect` or a \
         `panic!` there, and it holds a pointer to the file name. Index with \
         `get_unchecked`, do arithmetic with the `wrapping_*` methods, and match on \
         an `Option` instead of unwrapping it, and build with `--release`: an \
         unoptimized build records one for every call to a `#[track_caller]` method, \
         `get_unchecked` and `unwrap_unchecked` included, however the source is written"
    )
}

/// What rustc lowers into a call to `name`, if `name` is one of the C library
/// routines code generation emits on its own rather than because the source
/// called them.
///
/// A struct or array copied by value, `copy_from_slice`, a `[0; N]`
/// initializer or an `==` between byte arrays compile into `memcpy`, `memset`,
/// `memmove`, `memcmp` or `bcmp` once they are too large to inline. A normal
/// link takes those from libc or `compiler_builtins`; here they resolve only if
/// the target happens to import them, which a C program that never copies
/// memory itself does not. Reported as plain unresolved symbols, they looked
/// like a call the user wrote, and the hint about `core::panicking` pointed at
/// the wrong fix.
///
/// `strlen` is in the same position. LLVM recognises a loop that counts bytes
/// up to a NUL -- `while *p.add(n) != 0 { n += 1 }`, the obvious way to walk a
/// C string -- and replaces it with a call to `strlen`, and `CStr::from_ptr`
/// calls it outright. A C program that measures no string of its own imports
/// no `strlen`, so a splice whose source never names it failed on it, and the
/// message said nothing about where the call came from. `wcslen` is the same
/// idiom over `wchar_t`. The loop-written definition the message asks for does
/// not recurse into itself: LLVM leaves the idiom alone inside a function of
/// that name.
fn compiler_libcall(name: &str) -> Option<&'static str> {
    Some(match name {
        "memcpy" => "copies too large to inline (a struct or array moved by value, \
                     `copy_from_slice`)",
        "memmove" => "copies whose source and destination may overlap (`copy_within`, \
                      `ptr::copy`, a slice `rotate`)",
        "memset" => "fills too large to inline (a `[0; N]` or `[x; N]` initializer, \
                     `fill`, zeroing a large struct)",
        "memcmp" | "bcmp" => "comparisons of byte arrays and slices too large to \
                              inline (`==` between `[u8; N]` or `&[u8]`)",
        "strlen" => "a loop that counts bytes up to a NUL terminator (`while *p.add(n) \
                     != 0 { n += 1 }`), which LLVM recognises and replaces with the \
                     call, and for `CStr::from_ptr`",
        "wcslen" => "a loop that counts `wchar_t`s up to a NUL terminator, which LLVM \
                     recognises and replaces with the call",
        _ => return None,
    })
}

/// A C library routine that does everything `name` is called for, when `name`
/// is one of the [`compiler_libcall`]s that has one.
///
/// A normal link never needs this, since libc defines both. Here only what the
/// target imports is there to bind to, and what rustc calls is not what a C
/// program does: `==` between byte slices becomes `bcmp`, which C code never
/// writes, while the target compares its own buffers with `memcmp`. `bcmp`
/// only promises zero for equal and nonzero otherwise, which `memcmp` does too
/// (glibc's `bcmp` *is* `memcmp`). Likewise `memmove` is a `memcpy` that also
/// allows the buffers to overlap. So a splice that compared two slices was
/// refused against a target that imports `memcmp`, and asked for a hand-written
/// byte loop in place of the routine sitting in the target's PLT.
fn libcall_stand_in(name: &str) -> Option<&'static str> {
    match name {
        "bcmp" => Some("memcmp"),
        "memcpy" => Some("memmove"),
        _ => None,
    }
}

/// The call LLVM rewrites into one to `name`, if `name` is a C library routine
/// it substitutes for a formatted-output call.
///
/// LLVM treats `printf` and its relatives as known functions, and turns a call
/// whose format it can see, and whose result is unused, into a cheaper
/// routine: `printf("%s\n", s)` becomes `puts(s)`, `fprintf(f, "x")` becomes
/// `fputc`, `sprintf(d, "%s", s)` becomes `strcpy`. A splice that calls the
/// `printf` its target imports then needs a `puts` the target may well not
/// import -- a C program that does all its output through `printf` imports
/// nothing else. Unlike `memcpy` there is nothing to write by hand: the crate
/// attribute `#![no_builtins]` stops the rewrite and leaves the call that was
/// written, which is the one the target can satisfy.
fn stdio_rewrite(name: &str) -> Option<&'static str> {
    Some(match name {
        "puts" => "a `printf` of a plain line (`\"done\\n\"`) or of `\"%s\\n\"` whose \
                   result is unused",
        "putchar" => "a `printf` of a single character (`\"x\"`, `\"%c\"`) whose result is \
                      unused, or a `puts(\"\")`",
        "fputs" => "an `fprintf` of `\"%s\"` whose result is unused",
        "fputc" => "an `fprintf` of a single character (`\"x\"`, `\"%c\"`) whose result is \
                    unused",
        "fwrite" => "an `fprintf` of a format with no `%` in it whose result is unused, or \
                     an `fputs` of a string literal",
        "strcpy" => "a `sprintf` of `\"%s\"` whose result is unused",
        "stpcpy" => "a `sprintf` of `\"%s\"` whose result is used",
        _ => return None,
    })
}

/// What rustc lowers into a call to `name`, if `name` is a routine of the C
/// math library.
///
/// The float methods the CPU has no instruction for -- `sin`, `exp`, `powf`,
/// `atan2`, `cbrt`, ... -- are implemented by calling libm, and so is `%` on
/// `f32`/`f64`, which compiles into `fmod`/`fmodf` on every target. A normal
/// link takes them from libm; here they resolve only if the target imports
/// them, which a C program that does no floating point of its own does not.
/// Reported as plain unresolved symbols, a `%` looked like a call the crate
/// never made, and the hint about `core::panicking` pointed at the wrong fix.
///
/// The `f32` variant of each routine is its `f64` name with an `f` appended
/// (`sinf`, `fmodf`), which is how both are recognised from one list.
fn libm_routine(name: &str) -> Option<&'static str> {
    const LIBM: &[&str] = &[
        "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "ceil",
        "copysign", "cos", "cosh", "erf", "erfc", "exp", "exp10", "exp2", "expm1", "fdim",
        "floor", "fma", "fmax", "fmin", "fmod", "frexp", "hypot", "ldexp", "lgamma",
        "lgamma_r", "log", "log10", "log1p", "log2", "modf", "nearbyint", "pow", "rint",
        "round", "roundeven", "sin", "sinh", "sqrt", "tan", "tanh", "tgamma", "trunc",
    ];
    let base = if LIBM.contains(&name) {
        name
    } else {
        name.strip_suffix('f').filter(|b| LIBM.contains(b))?
    };
    Some(if base == "fmod" {
        "a `%` between two floats (no CPU has an instruction for it)"
    } else {
        "a float method the CPU has no instruction for (`sin`, `exp`, `ln`, `powf`, \
         `atan2`, `cbrt`, ..., and on x86-64 without SSE4.1 `floor`, `ceil`, `round` \
         and `trunc` too), which the standard library implements by calling libm"
    })
}

/// Whether `name` is one of the aarch64 "outline atomics" helpers.
///
/// `aarch64-unknown-linux-gnu` turns on `outline-atomics` by default, so every
/// atomic read-modify-write -- `fetch_add`, `swap`, `compare_exchange` on any
/// `Atomic*` -- compiles into a call to `__aarch64_{cas,swp,ldadd,ldclr,ldeor,
/// ldset}<size>_<ordering>`, which picks LSE or LL/SC at run time. A normal
/// link takes them from `compiler_builtins`; here they resolve only if the
/// target happens to define them, which a C program built by GCC rarely does.
/// Unlike `memcpy` they are not worth writing by hand: a codegen flag makes
/// rustc inline the atomic instead.
fn is_outline_atomic(name: &str) -> bool {
    name.starts_with("__aarch64_")
}

/// What rustc lowers into a call to `name`, if `name` is one of the arithmetic
/// helpers of the compiler runtime (libgcc's names, which `compiler_builtins`
/// provides for Rust).
///
/// Code generation calls one wherever the CPU has no instruction for the
/// operation: `/` and `%` on `u128`/`i128` (`__udivti3`, `__modti3`), `as`
/// between a float and a 128-bit integer (`__floatuntidf`, `__fixdfti`),
/// `f64::powi` (`__powidf2`) on any target, and on 32-bit ones 64-bit division
/// or software floating point too. A normal link takes them from
/// `compiler_builtins`; here they resolve only if the target defines them,
/// which a dynamically linked C program does not. Reported as plain
/// unresolved symbols they named a function the crate never calls, and the
/// hint about `core::panicking` pointed at the wrong fix.
///
/// The names are recognised by libgcc's scheme -- an operation, a machine
/// mode for its operands (`si`/`di`/`ti` for 32/64/128-bit integers,
/// `sf`/`df`/`tf`/`xf`/`hf` for floats) and the operand count -- rather than
/// listed, since there are a few hundred of them across the targets resplice
/// handles. The scheme is distinctive enough that no libc function matches it.
fn compiler_builtins_helper(name: &str) -> Option<&'static str> {
    const INT: [&str; 3] = ["si", "di", "ti"];
    const FLOAT: [&str; 5] = ["sf", "df", "tf", "xf", "hf"];
    let is_mode = |m: &str| INT.contains(&m) || FLOAT.contains(&m);

    let rest = name.strip_prefix("__")?;
    if rest.starts_with("aeabi_") {
        return Some(
            "operations the ARM EABI leaves to its runtime library (integer division \
             on a core without a divide instruction, 64-bit division and shifts, \
             floating point without an FPU)",
        );
    }
    // `float[un]<int><float>` and `fix[uns]<float><int>`: conversions, which
    // carry two modes and no operand count.
    let conversion = |op: &str, from: &[&str], to: &[&str]| {
        rest.strip_prefix(op)
            .and_then(|r| r.split_at_checked(2))
            .is_some_and(|(a, b)| from.contains(&a) && to.contains(&b))
    };
    if conversion("float", &INT, &FLOAT)
        || conversion("floatun", &INT, &FLOAT)
        || conversion("fix", &FLOAT, &INT)
        || conversion("fixuns", &FLOAT, &INT)
    {
        return Some(
            "an `as` conversion between a float and an integer the CPU cannot convert \
             in one instruction (`u128`/`i128` on any target, any width without an FPU)",
        );
    }
    // `<op><mode><operand count>`, e.g. `udivti3`, `powidf2`, `extenddftf2`.
    let (stem, arity) = rest.split_at_checked(rest.len().checked_sub(1)?)?;
    if !matches!(arity, "2" | "3" | "4") {
        return None;
    }
    let (op, mode) = stem.split_at_checked(stem.len().checked_sub(2)?)?;
    if op.is_empty() || !op.bytes().all(|b| b.is_ascii_lowercase()) || !is_mode(mode) {
        return None;
    }
    Some(if op == "powi" {
        "`f32::powi`/`f64::powi` with an exponent not known at compile time"
    } else if op.contains("div") || op.contains("mod") {
        "a `/` or `%` wider than the CPU divides in one instruction (`u128`/`i128` on \
         any target, 64-bit integers on a 32-bit one)"
    } else if op.starts_with("mul") {
        "a multiplication wider than the CPU multiplies in one instruction, or an \
         overflow-checked one (`checked_mul`, `overflowing_mul`) at that width"
    } else {
        "arithmetic the CPU has no instruction for at that width or format (a \
         128-bit shift, floating point without an FPU, `f128`)"
    })
}

/// What compiled into a reference to `name`, and how to write the splice
/// without it, if `name` is something only the precompiled standard library
/// (`core`, `alloc`, `std`) or its unwinder defines.
///
/// One generic sentence about `core::panicking` used to cover all of these,
/// and it named the wrong cause for the commonest ones: the abort-on-unwind
/// guard (`panic_cannot_unwind`), which a splice gets without a single checked
/// operation in it and which only `panic = "abort"` removes, and the overflow
/// checks and shared generic instances of a debug build, which only
/// `--release` removes. Each kind has a different fix, so each is named.
///
/// Names are matched by their length-prefixed identifiers, which both the v0
/// (`_RNvNtCs..._4core9panicking18panic_bounds_check`) and the legacy
/// (`_ZN4core9panicking18panic_bounds_check17h...E`) manglings share.
fn std_symbol_hint(name: &str) -> Option<&'static str> {
    let has = |ident: &str| name.contains(&format!("{}{ident}", ident.len()));
    let any = |idents: &[&str]| idents.iter().any(|i| has(i));

    if matches!(name, "rust_eh_personality" | "_Unwind_Resume")
        || any(&["panic_cannot_unwind", "panic_in_cleanup"])
    {
        return Some(
            "It belongs to the abort-on-unwind guard rustc puts around an `extern \"C\"` \
             function that calls something which may panic, so that the panic aborts \
             instead of unwinding into the function's C caller. Add `panic = \"abort\"` \
             to the Cargo profile the replacement crate is built with -- `[profile.release]`, \
             building with `--release` -- which leaves nothing to unwind and so no guard",
        );
    }
    let in_core = name.starts_with("_ZN4core")
        || name.starts_with("_ZN5alloc")
        || name.starts_with("_ZN3std")
        || (name.starts_with("_R")
            && ["4core", "5alloc", "3std"]
                .iter()
                .any(|c| name.contains(&format!("_{c}")) || name.contains(&format!("C{c}"))))
        || ["core..", "alloc..", "std.."]
            .iter()
            .any(|c| name.contains(&format!("$LT${c}")) || name.contains(&format!("$u20${c}")));
    if !in_core {
        return None;
    }
    let ops = ["add", "sub", "mul", "neg", "shl", "shr"];
    if ops.iter().any(|op| has(&format!("panic_const_{op}_overflow"))) {
        return Some(
            "It is the panic of an arithmetic overflow check, which a debug build puts on \
             every `+`, `-`, `*`, negation and shift. Build with `--release` (or set \
             `overflow-checks = false` in the profile), or use the `wrapping_*` methods",
        );
    }
    if any(&[
        "panic_const_div_by_zero",
        "panic_const_rem_by_zero",
        "panic_const_div_overflow",
        "panic_const_rem_overflow",
    ]) {
        return Some(
            "It is the panic of the check rustc puts on a `/` or `%` whose divisor it \
             cannot prove nonzero (and, for a signed one, not -1 under a `MIN` dividend), \
             in a release build too. Test the divisor before dividing (`if b != 0`, plus \
             `b != -1` for a signed one) so the check folds away, or divide an unsigned \
             value by a `NonZero` one. Only an optimized build folds it: a debug build keeps \
             the check behind any test, so build with `--release` as well",
        );
    }
    if any(&[
        "panic_bounds_check",
        "slice_index_fail",
        "slice_start_index_len_fail",
        "slice_end_index_len_fail",
        "slice_index_order_fail",
        "slice_error_fail",
        "slice_error_fail_ct",
        "slice_error_fail_rt",
    ]) {
        return Some(
            "It is the panic of an index or range bounds check (`t[i]`, `t[a..b]`, `s[a..b]` \
             on a `str`, which also checks the bounds are on `char` boundaries), which \
             stays in a release build unless the index is provably in range. Index with \
             `get_unchecked`, or mask the index into range (`t[i & 3]` on a 4-element \
             array). Only an optimized build proves a masked index in range: a debug build \
             keeps the check however the index is written, so build with `--release` as well",
        );
    }
    if any(&["unwrap_failed", "expect_failed"]) {
        return Some(
            "It is the panic of an `unwrap` or `expect`. Use a `match` or `if let` instead, \
             or `unwrap_unchecked` where the value is known to be there",
        );
    }
    // A debug build checks the safety precondition of `get_unchecked`,
    // `unwrap_unchecked`, `from_raw_parts` and the like, and aborts through
    // these when it fails. The generic advice below told a splice that
    // already used `get_unchecked` to use `get_unchecked`.
    if any(&["panic_nounwind", "panic_nounwind_fmt", "panic_nounwind_nobacktrace"]) {
        return Some(
            "It is the abort of the precondition check a build with debug assertions \
             gives the standard library's `unsafe` methods (`get_unchecked`, \
             `unwrap_unchecked`, `slice::from_raw_parts`, `copy_nonoverlapping`, ...), \
             however the call is written. Build with `--release`, or set \
             `debug-assertions = false` in the profile",
        );
    }
    // A build with debug assertions also checks every dereference of a raw
    // pointer for null and misalignment, and panics through these. The
    // generic advice below named `get_unchecked`, `wrapping_*` and
    // `unwrap_unchecked`, none of which a `*p` can be rewritten into.
    if any(&[
        "panic_null_pointer_dereference",
        "panic_misaligned_pointer_dereference",
    ]) {
        return Some(
            "It is the panic of the null and alignment check a build with debug assertions \
             puts on every dereference of a raw pointer (`*p`, `(*p).field`, `*p = v`), \
             however the pointer is obtained. Build with `--release`, or set \
             `debug-assertions = false` in the profile",
        );
    }
    if has("panicking") {
        return Some(
            "It is one of `core::panicking`'s entry points, which a `panic!`, `assert!`, \
             `unreachable!`, a checked operation, or a debug build's precondition check \
             compiles into. Write the splice without the check (`get_unchecked`, \
             `wrapping_*`, `unwrap_unchecked`), and build with `--release`",
        );
    }
    // The panics `core` raises from its own modules rather than through
    // `core::panicking`: `sort`'s check for an inconsistent comparator
    // (`smallsort::panic_on_ord_violation`), `RefCell`'s borrow checks
    // (`cell::panic_already_borrowed`), `strict_*` arithmetic
    // (`num::overflow_panic::add`), `isqrt`/`ilog10` of a negative value. The
    // generic code that calls them is inlined into a release build like any
    // other, and the call stays, so the fallback below -- which tells the user
    // to build with `--release` -- sent someone who already had back to the
    // same error. The `core::panic` module (`Location`, `PanicInfo`) is the
    // machinery rather than a panic, and is left to the fallback.
    if name.contains("panic") && !has("panic") && !name.contains("..panic..") {
        return Some(
            "It is a panic the standard library raises from inside one of its own \
             routines, which stays in a release build: a `sort`/`sort_unstable` that finds \
             its comparator inconsistent, a `RefCell` borrowed twice, `strict_*` \
             arithmetic that overflows, `isqrt`/`ilog` of a value out of range. The section \
             the reference is in names the routine that makes the call; write the splice \
             without that routine (a sort of its own, a `Cell` or raw pointer instead of \
             a `RefCell`, `wrapping_*` arithmetic)",
        );
    }
    // `core::fmt`: `fmt::write`, the `Display`/`Debug`/`LowerHex`/... impls of
    // the primitives, `Formatter` and its builders. A `write!` or
    // `format_args!` with a placeholder calls them from a release build too,
    // since they are neither generic nor `#[inline]`, so the fallback's
    // `--release` left someone formatting an integer with the same error and
    // no word of what in their code put it there. A debug build references
    // them even for a `write!` of a plain literal, which an optimized one
    // reduces to a `write_str`, so `--release` still comes first.
    if name.contains("4core3fmt") {
        return Some(
            "It is part of `core::fmt`, the formatting machinery that `write!`, \
             `format_args!` and every `{}`/`{:?}` placeholder compile into, which exists only \
             precompiled. A debug build calls it even for a `write!` of a plain string \
             literal, so build with `--release` first. A placeholder that formats a value \
             at run time keeps it in a release build too: format the value by hand (write \
             an integer's digits into the buffer yourself), or call a formatting function \
             the target imports (`snprintf`, `sprintf`, ...)",
        );
    }
    Some(
        "It is an item of the precompiled standard library. A debug build calls the \
         standard library's own copies of generic code (`Option::expect`, slice \
         iterators, ...) and of what a release build inlines, rather than compiling them \
         into the crate: build with `--release`. An item that is not generic or \
         `#[inline]` exists only in that precompiled form, so write the splice without it",
    )
}

/// The crate a Rust-mangled `name` belongs to, read from the root of its path:
/// `helper` in `_ZN6helper4mul317h0123456789abcdefE` (legacy) and in
/// `_RNvCs1234_6helper4mul3` (v0).
///
/// Asked only of a name nothing could resolve and [`std_symbol_hint`] did not
/// place in the standard library, which leaves a crate the replacement crate
/// depends on: the rlib's own items are defined in its own members. Splitting
/// shared code into a helper crate is an ordinary thing to do, and the error
/// for it used to talk about `core::panicking` instead of the dependency.
///
/// `None` for anything not read with certainty -- a name that is not
/// Rust-mangled, a v0 path rooted at an impl (`M`/`X`/`Y`) or with a
/// Punycode identifier, a legacy path whose first component is not an
/// identifier -- which leaves those to the generic message.
fn rust_crate_of(name: &str) -> Option<&str> {
    // A decimal length followed by that many bytes of identifier.
    fn ident(s: &str) -> Option<&str> {
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        let len: usize = s[..digits].parse().ok()?;
        let rest = &s[digits..];
        // v0 separates an identifier that starts with a digit or `_` from its
        // length with an `_`; legacy never starts an identifier with a digit.
        let rest = rest
            .strip_prefix('_')
            .filter(|r| r.as_bytes().first().is_some_and(|b| b.is_ascii_digit() || *b == b'_'))
            .unwrap_or(rest);
        rest.get(..len)
    }
    let krate = if let Some(rest) = name.strip_prefix("_ZN") {
        ident(rest)?
    } else {
        // `_R`, an optional decimal encoding version, then the path: one `N`
        // and namespace tag per level of nesting, down to the `C` of the
        // crate root and its optional `s<base62>_` disambiguator.
        let rest = name.strip_prefix("_R")?.trim_start_matches(|c: char| c.is_ascii_digit());
        let mut b = rest.as_bytes();
        while let [b'N', ns, tail @ ..] = b {
            if !ns.is_ascii_alphabetic() {
                return None;
            }
            b = tail;
        }
        let mut rest = std::str::from_utf8(b).ok()?.strip_prefix('C')?;
        if let Some(r) = rest.strip_prefix('s') {
            rest = &r[r.find('_')? + 1..];
        }
        ident(rest)?
    };
    let is_ident = !krate.is_empty()
        && !krate.as_bytes()[0].is_ascii_digit()
        && krate.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    is_ident.then_some(krate)
}

/// Link every object member of the rlib into the shared injected blob + patch
/// list.
///
/// Returns whether any of it is code -- a `fn` splice, or a section of code
/// in the injected segment -- for [`Binary::drop_branch_target_marking`].
fn link_objects<'d>(
    objs: &[object::File<'d>],
    target: &Binary,
    base: u64,
    blob: &mut Vec<u8>,
    patches: &mut Vec<Patch>,
    retargets: &mut Vec<Retarget>,
) -> Result<bool> {
    let arch = target.architecture();
    let endian = target.endian();
    let is_64 = target.is_64();

    // How long each member's own numbering of sections and symbols is, which is
    // what sizes the rows of the tables keyed by them. See [`IdTable`].
    //
    // One past the highest index rather than a count: `sections()` and
    // `symbols()` both skip ELF's index 0 (the null section header, the null
    // symbol), so an object's indices run `1..=count` and a row of `count`
    // slots is one short.
    let one_past = |max: Option<usize>| max.map_or(0, |m| m + 1);
    let sec_lens: Vec<usize> = objs
        .iter()
        .map(|o| one_past(o.sections().map(|s| s.index().0).max()))
        .collect();
    let sym_lens: Vec<usize> = objs
        .iter()
        .map(|o| one_past(o.symbols().map(|s| s.index().0).max()))
        .collect();

    // The splice sections, across every member. Everything else goes into
    // `secs` only once the closure below reaches it; see [`read_sec`].
    let mut secs: IdTable<Sec<'d>> = IdTable::new(&sec_lens);
    let mut syms: IdTable<SymInfo<'d>> = IdTable::new(&sym_lens);
    let mut splice_idxs: Vec<SecId> = Vec::new();

    for (mi, obj) in objs.iter().enumerate() {
        verify_arch(obj, target)?;
        // This member's splice sections, flagged by section index for
        // [`check_one_item_per_splice`].
        let mut mine: Vec<bool> = Vec::new();
        for index in splice_candidates(obj) {
            let section = obj.section_by_index(index).map_err(|e| {
                anyhow!("bad section index {} in archive member {mi}: {e}", index.0)
            })?;
            // A candidate is only a prefix match on the raw string table;
            // the name decoded in full is what decides. One that cannot be
            // decoded -- not UTF-8, or unterminated -- cannot name a range,
            // and a `.rspl.` section without one used to be entered as a
            // splice anyway, which nothing downstream expects.
            let name = match section.name() {
                Ok(name) => name,
                Err(e) => bail!(
                    "splice section {:?} in archive member {mi} has a name that could \
                     not be read ({e}), so it does not name a `.rspl.<begin>.<end>` range",
                    String::from_utf8_lossy(section.name_bytes().unwrap_or(b""))
                ),
            };
            let Some(splice) = splice_range(name)? else {
                continue;
            };
            let id = (mi, index.0);
            splice_idxs.push(id);
            secs.insert(id, sec_header(&section, Some(splice)))?;
            if mine.len() <= id.1 {
                mine.resize(id.1 + 1, false);
            }
            mine[id.1] = true;
        }
        // Two items given the same range share a section name, which rustc
        // merges within a codegen unit; only this member's symbol table still
        // shows that there were two. See [`check_one_item_per_splice`].
        if !mine.is_empty() {
            check_one_item_per_splice(obj, &mine)?;
            if arch == Architecture::Arm {
                check_no_thumb_splice(obj, &mine)?;
            }
        }
    }

    if splice_idxs.is_empty() {
        return Ok(false);
    }
    let mut has_code = splice_idxs.iter().any(|&si| secs[si].code);

    // Translate each region to a file offset before resolving anything: the
    // *whole* region has to be file-backed by one segment, not just `begin`.
    // A region that runs off the end of the segment mapping it would otherwise
    // be written over whatever the file holds past that segment -- see
    // [`Binary::va_range_to_offset`]. Appending the injected segment only grows
    // the image, so these offsets stay valid across the injection.
    //
    // This comes first because everything after it assumes the splice sits in
    // the target at all. A `begin` that is not -- typically a run-time address
    // copied out of a debugger, `0xaaaaaaaa0900` for a PIE's `0x900` -- used to
    // get as far as the relocations, which refused the call to the first helper
    // as out of reach and suggested an `--inject-base`, which no base can fix.
    //
    // Translated as a batch, because the program-header table cannot be cached
    // across a patch and reading it once per splice is most of what placing a
    // few thousand of them costs. See [`Binary::va_range_to_offsets`].
    let mut splice_off: IdTable<usize> = IdTable::new(&sec_lens);
    let translated = target.va_range_to_offsets(splice_idxs.iter().map(|&si| {
        let (begin, end) = secs[si].splice.unwrap();
        (begin, end - begin, secs[si].code)
    }))?;
    for (&si, off) in splice_idxs.iter().zip(translated) {
        let (begin, end) = secs[si].splice.unwrap();
        let off = off.with_context(|| format!("splice {begin:#x}..{end:#x}"))?;
        splice_off.insert(si, off)?;
    }

    // The words of those regions the dynamic loader writes at startup, over
    // whatever is patched into them. Each splice is held to them once its
    // relocations are applied below; see [`loader_overwrites`].
    let loader_slots = target.loader_slots(
        &splice_idxs
            .iter()
            .map(|&si| secs[si].splice.unwrap())
            .collect::<Vec<_>>(),
    )?;
    let word: usize = if is_64 { 8 } else { 4 };
    let pointer = arch::pointer_reloc(arch);

    // Index of what the rlib's members define, for references that are
    // undefined in the member carrying them. See [`exports_for`].
    let mut exports: Option<HashMap<&str, Def>> = None;

    // Transitive closure: starting from the splice sections, pull in every
    // section reachable through a relocation, in any member. Splice sections
    // are pinned to their `begin` address; everything else is injected.
    //
    // Sorted, so the layout below -- and therefore every injected address and
    // every byte of the patched binary -- is fixed by the ids alone and not by
    // the order the sections were collected in.
    splice_idxs.sort_unstable();

    // The sections the walk reaches beyond the splices, in the order it reaches
    // them, which is the order they are laid out in the blob. Every section the
    // link includes is a splice or one of these; see `included` below.
    let mut inject_order: Vec<SecId> = Vec::new();
    // `secs`' own keys are the membership test for the walk: a section is in it
    // exactly when it has been reached. `inject_order` cannot serve, because it
    // has to keep its insertion order and scanning it for every reference
    // visited makes collecting the closure quadratic in the number of sections
    // reached. A crate that reimplements a few thousand functions reaches tens
    // of thousands of them, each helper and `.rodata` constant in its own
    // section.
    let mut work: Vec<SecId> = splice_idxs.clone();
    // Scratch for the sections each visited section turns out to reference,
    // reused across the walk rather than allocated per section: a crate of a
    // few thousand splices visits tens of thousands of them.
    let mut referenced: Vec<SecId> = Vec::new();
    // Every included section's relocations, end to end; each `Sec` holds its
    // own range of this. See [`Sec::relocs`].
    let mut rels: Vec<Rel> = Vec::new();
    while let Some(si) = work.pop() {
        let (relocs, has_got) = extract_relocs(
            objs,
            arch,
            si,
            &mut rels,
            &mut syms,
            &mut exports,
            &mut referenced,
        )?;
        for &secj in &referenced {
            if secs.get(secj).is_none() {
                secs.insert(secj, read_sec(objs, secj)?)?;
                inject_order.push(secj);
                work.push(secj);
            }
        }
        let sec = secs.get_mut(si).expect("reached section is in `secs`");
        sec.relocs = relocs;
        sec.has_got = has_got;
    }
    // Every section the link includes: the splices, then what they reach.
    let included = || splice_idxs.iter().chain(&inject_order).copied();

    // The closure is settled, so now read the contents of just those sections.
    //
    // A read that fails has to be an error, not an empty section. `object`
    // refuses a section whose `sh_offset`/`sh_size` run past the end of the
    // archive member -- which a truncated or otherwise damaged rlib has -- and
    // substituting zero bytes for it turns that into a silent miscompile: a
    // splice with nothing to relocate is then patched as an empty replacement,
    // so `patch_bytes` NOP-fills the whole of `[begin, end)` and the target
    // simply falls through the function that used to be there, reported as a
    // successful splice. A referenced helper read that way is injected as zero
    // bytes, and the calls to it land on whichever section follows it in the
    // blob.
    //
    // The symbols reached through a GOT-style relocation are collected on the
    // way past, in the order the slots are to be laid out in. That used to be
    // a pass of its own over the same sections in the same order, and it is
    // the relocations it had to walk to find them: a crate of a few thousand
    // splices reaches tens of thousands of sections and ten times as many
    // relocations, while the GOT it ends up with is usually empty.
    let mut got_syms: Vec<SymId> = Vec::new();
    for si in included() {
        let sec = secs.get_mut(si).expect("included section is in `secs`");
        sec.bytes = objs[si.0]
            .section_by_index(object::SectionIndex(si.1))
            .and_then(|s| s.data())
            .map_err(|e| {
                anyhow!(
                    "failed to read the contents of section {:?}: {e}",
                    sec_name(objs, si)
                )
            })?;
        if sec.has_got {
            got_syms.extend(
                rels[sec.relocs.clone()]
                    .iter()
                    .filter(|r| arch::needs_got(arch, r.r_type))
                    .map(|r| r.sym),
            );
        }
    }

    // A splice whose code fits its `[begin, end)` region is pinned there and
    // patched directly. One that is too large is relocated into the injected
    // segment, with a jump written at `begin` to reach it (a trampoline).
    //
    // Both of those moves assume the splice is *code*. A `#[Splice]` on a
    // `static` replaces data byte-for-byte, and neither works for it:
    //
    // - Oversized, it would be trampolined, leaving a branch instruction
    //   where the target expects a table. The target then reads the branch's
    //   encoding as data, and the real bytes sit unreferenced in the injected
    //   segment.
    // - Undersized, `patch_bytes` fills the remainder of the region with NOP
    //   *instructions*, so the tail of the replaced table becomes whatever
    //   this architecture's NOP happens to encode as.
    //
    // Both are invisible downstream -- `resplice` reports success -- so a data
    // splice has to match its range exactly.
    let mut oversized: Vec<SecId> = Vec::new();
    let mut sec_va: IdTable<u64> = IdTable::new(&sec_lens);
    for &si in &splice_idxs {
        let sec = &secs[si];
        let (begin, end) = sec.splice.unwrap();
        let region = (end - begin) as usize;
        if !sec.code && sec.bytes.len() != region {
            bail!(
                "data splice {begin:#x}..{end:#x} is {} bytes but its range is {region}; \
                 a `static` splice replaces its range byte-for-byte, so the two have to \
                 match exactly -- adjust `begin`/`end` or the size of the `static`",
                sec.bytes.len()
            );
        }
        // A code splice is executed from `begin`, and its NOP fill (or the
        // trampoline's) runs up to `end`. On a fixed-width architecture both
        // have to be instruction boundaries: a `begin` off one has the CPU
        // fetch the replacement's first instruction from a misaligned address
        // (SIGILL/SIGBUS on aarch64), and an `end` off one leaves the fill
        // writing the head of a NOP over the head of the instruction that
        // follows, which the target then decodes as garbage. Either way the
        // patch was reported as applied. A `static` can sit anywhere, so data
        // splices are exempt.
        let align = arch.insn_align();
        if sec.code && (begin % align != 0 || end % align != 0) {
            // The one way to read such a range out of a correct disassembly:
            // Thumb code, whose instructions are 2 bytes on a 2-byte boundary.
            // A target with a symbol table has had it refused as Thumb before
            // getting here, so this is what a stripped one is told.
            let thumb = if arch == Architecture::Arm {
                ". A function that starts or ends 2 bytes off one is Thumb (T32) code, \
                 which resplice cannot splice: it writes A32 code only"
            } else {
                ""
            };
            bail!(
                "code splice {begin:#x}..{end:#x} does not start and end on an \
                 instruction boundary; every {arch:?} instruction is {align} bytes \
                 on a {align}-byte boundary, so `begin` and `end` must both be \
                 multiples of {align}{thumb}"
            );
        }
        if sec.bytes.len() <= region {
            sec_va.insert(si, begin)?;
        } else {
            oversized.push(si);
        }
    }

    // Lay the injected referenced sections, then any relocated oversized
    // splices, into the shared blob and assign each a virtual address.
    let mut inj_blob_off: IdTable<usize> = IdTable::new(&sec_lens);
    let blob_layout = inject_order.iter().chain(oversized.iter());
    for &si in blob_layout {
        let sec = &secs[si];
        // A thread-local is not data at an address. `.tdata`/`.tbss` are the
        // template the loader copies into each thread's TLS block, and code
        // reaches a thread-local through an offset into that block, assigned
        // by a linker that lays the block out. The target's block is already
        // laid out and resplice cannot grow it, so injecting the template
        // would put bytes in the segment that no thread ever reads. This used
        // to fall through to the relocations, which refused the access as
        // "unsupported aarch64 relocation type 562" (or the x86-64 `TLSGD`,
        // ...) -- true, but a number that does not say what the user wrote.
        if sec.tls {
            bail!(
                "splice references thread-local section {:?} (a `thread_local!` or \
                 `#[thread_local]` static); a thread-local lives in each thread's TLS \
                 block rather than at an address, and resplice cannot add to the \
                 target's TLS block, so thread-locals are not supported",
                sec_name(objs, si)
            );
        }
        if sec.writable {
            return Err(anyhow!(
                "splice references writable section {:?}; injecting writable data \
                 (mutable statics/.bss) is not yet supported",
                sec_name(objs, si)
            ));
        }
        check_align(|| sec_name(objs, si).to_owned(), sec.align, base)?;
        pad_to(blob, sec.align)?;
        let va = base + blob.len() as u64;
        let bytes = sec.bytes;
        sec_va.insert(si, va)?;
        inj_blob_off.insert(si, blob.len())?;
        blob.extend_from_slice(bytes);
        has_code |= sec.code;
    }

    // Everything the closure leaves undefined has to come from the target
    // itself, and that is the whole list: `syms` holds exactly the symbols the
    // included sections' relocations reference, and `extract_relocs` has
    // already rebound the ones another member of the rlib defines. Asking for
    // them in one go is what keeps the target's symbol tables to a single pass
    // -- see [`Binary::target_symbols`]. The stand-in of each libcall that has
    // one is asked about in the same pass.
    let undefined = || syms.iter().map(|(_, s)| s).filter(|s| s.undefined).map(|s| s.name);
    let stand_in = |name| -> Option<&'d str> { libcall_stand_in(name) };
    let target_syms = target.target_symbols(undefined().chain(undefined().filter_map(stand_in)))?;

    // A libcall the target offers nothing for is bound to its stand-in instead
    // when the target offers that (see [`libcall_stand_in`]). Only then: a
    // name the target does define, even unusably, keeps its own binding, and
    // one with no stand-in in the target keeps the refusal that names it.
    let offers = |name: &str| {
        target_syms.got_slot(name).is_some() || !matches!(target_syms.resolve(name), Ok(None))
    };
    let stand_ins: HashMap<&str, &str> = undefined()
        .filter(|&name| !offers(name))
        .filter_map(|name| Some((name, libcall_stand_in(name)?)))
        .filter(|&(_, alt)| offers(alt) && target_syms.resolve(alt).is_ok())
        .collect();
    let target_name = |name| stand_ins.get(name).copied().unwrap_or(name);

    // The target's own GOT slot for a symbol the rlib leaves undefined, when
    // it has one. A GOT reference to such a symbol goes through that slot,
    // exactly as the target's own code does, rather than through one
    // synthesized here or relaxed away: the slot is where the dynamic loader
    // puts whichever definition wins at run time, which in a shared library
    // need not be the library's own. See [`crate::TargetSymbols::got_slot`].
    let target_got = |sym: SymId| -> Option<u64> {
        let s = syms.get(sym)?;
        if s.undefined { target_syms.got_slot(target_name(s.name)) } else { None }
    };

    // Synthesize a pointer-sized GOT slot per symbol referenced by a GOT-style
    // relocation, so an indirect load through the GOT reaches a real pointer.
    let got_width = arch::got_slot_width(is_64);
    let mut got: IdTable<(u64, usize)> = IdTable::new(&sym_lens);
    for sym in got_syms {
        if got.get(sym).is_none() && target_got(sym).is_none() {
            pad_to(blob, got_width as u64)?;
            let va = base + blob.len() as u64;
            got.insert(sym, (va, blob.len()))?;
            blob.resize(blob.len() + got_width, 0);
        }
    }

    // A function the target imports without a PLT stub -- one built with
    // `-fno-plt`, whose own calls are indirect through the GOT -- has no
    // address in the target for a call to be bound to: all there is of it is
    // the GOT slot the loader fills in. So a call or jump to one goes through
    // a stub laid into the injected segment, which jumps to whatever that slot
    // holds, exactly as the PLT entry the target lacks would have. One stub
    // per name, whichever members of the rlib call it.
    //
    // Without this the call was refused as a symbol the target "neither
    // defines nor imports", about a function `nm -D` lists as imported.
    //
    // The relocations are only walked when the target has a slot for some
    // name the rlib leaves undefined, which is rare.
    let mut stubs: HashMap<&str, u64> = HashMap::new();
    if target_syms.has_got_slots() {
        for si in included() {
            for r in &rels[secs[si].relocs.clone()] {
                if !arch::is_branch(arch, r.r_type) {
                    continue;
                }
                let s = &syms[r.sym];
                if !s.undefined || stubs.contains_key(s.name) {
                    continue;
                }
                let Some(slot) = target_syms.got_slot(target_name(s.name)) else {
                    continue;
                };
                // A name the target also offers an address for is called
                // there, and one it defines as something that cannot be
                // called is left for `resolve` to refuse.
                if !matches!(target_syms.resolve(target_name(s.name)), Ok(None)) {
                    continue;
                }
                pad_to(blob, arch.insn_align())?;
                let va = base + blob.len() as u64;
                let stub = arch::import_stub(arch, endian, va, slot).with_context(|| {
                    format!(
                        "call stub for {:?}, which the target imports through the GOT \
                         slot at {slot:#x}",
                        s.name
                    )
                })?;
                if let Some(stub) = stub {
                    blob.extend_from_slice(&stub);
                    stubs.insert(s.name, va);
                }
            }
        }
    }

    // Resolve a symbol index to its final virtual address.
    let resolve = |sym: SymId| -> Result<u64> {
        let s = syms
            .get(sym)
            .ok_or_else(|| anyhow!("relocation references unknown symbol {sym:?}"))?;
        if let Some(secj) = s.section {
            let base_va = sec_va
                .get(secj)
                .ok_or_else(|| anyhow!("symbol {:?} in un-laid-out section", s.name))?;
            // `st_value` is an offset into the section the symbol is defined
            // in, and nothing has vetted it: it is read back out of an rlib
            // whose symbol table may be damaged or crafted. One past the end
            // is allowed (an end marker names the first byte after the
            // section), anything further is not an offset into the section at
            // all, and adding it to the section's address yields whatever the
            // injected blob happens to hold there -- the next section's bytes,
            // a synthesized GOT slot, or an address past the end of the
            // injected segment that nothing maps.
            //
            // Only `st_value` is checked, not `st_value + addend`: an addend is
            // part of the relocation's own arithmetic rather than an offset
            // into the symbol's section (every x86-64 PC-relative type carries
            // -4 to account for the instruction tail), so it has no meaning to
            // bound.
            let len = secs
                .get(secj)
                .ok_or_else(|| anyhow!("symbol {:?} in unread section", s.name))?
                .bytes
                .len() as u64;
            if s.value > len {
                bail!(
                    "the rlib defines {:?} at offset {:#x} of section {:?}, which holds \
                     only {len} bytes. `st_value` is an offset into that section, so \
                     this is not a definition the reference can be pointed at: \
                     resolving it would aim the reference at whatever follows the \
                     section in the injected segment, or past the end of the segment \
                     altogether",
                    s.name,
                    s.value,
                    sec_name(objs, secj),
                )
            }
            Ok(base_va + s.value)
        } else if s.undefined {
            let bound = target_syms.resolve(target_name(s.name))?;
            bound.or_else(|| stubs.get(s.name).copied()).ok_or_else(|| {
                if let Some(slot) = target_syms.got_slot(s.name) {
                    return anyhow!(
                        "unresolved external symbol {name:?}: the target imports it only \
                         through the GOT slot at {slot:#x}, with no PLT stub to call it at \
                         (a target built with `-fno-plt`) and no definition, so it has no \
                         address in the target. resplice reaches such an import through a \
                         call stub of its own, which it builds for a call or a jump on \
                         aarch64 and x86-64 only; this reference is something else, or on \
                         another architecture. Define {name:?} in the replacement crate, \
                         or use a function the target defines or has a PLT stub for",
                        name = s.name,
                    );
                }
                if let Some(what) = compiler_libcall(s.name) {
                    return anyhow!(
                        "unresolved external symbol {name:?}: no member of the rlib \
                         defines it, and the target neither defines nor imports it. \
                         Nothing in the replacement crate has to call {name:?} for \
                         this to happen: rustc emits the call itself for {what}, \
                         leaving it for the linker to take from libc or \
                         `compiler_builtins`, and resplice reads neither. Define it in \
                         the replacement crate -- `#[unsafe(no_mangle)] pub unsafe \
                         extern \"C\" fn {name}(..)` with the C signature, written as a \
                         plain byte-at-a-time loop -- and the splice resolves to that \
                         copy instead",
                        name = s.name,
                    );
                }
                if let Some(what) = stdio_rewrite(s.name) {
                    return anyhow!(
                        "unresolved external symbol {name:?}: no member of the rlib \
                         defines it, and the target neither defines nor imports it. If \
                         the replacement crate does not call {name:?} itself, the call \
                         is LLVM's: it treats the C library's formatted-output routines \
                         as known functions and rewrites {what} into a call to \
                         {name:?}, which the target need not import even when it \
                         imports the routine the crate called. Add `#![no_builtins]` \
                         at the top of the replacement crate's `lib.rs` to keep the \
                         call as written; if the crate does call {name:?}, call a \
                         routine the target imports instead, or define it in the \
                         replacement crate",
                        name = s.name,
                    );
                }
                if is_outline_atomic(s.name) {
                    return anyhow!(
                        "unresolved external symbol {name:?}: no member of the rlib \
                         defines it, and the target neither defines nor imports it. \
                         It is an aarch64 outline-atomics helper: rustc compiles an \
                         atomic read-modify-write (`fetch_add`, `swap`, \
                         `compare_exchange`, ...) into a call to it, leaving the linker \
                         to take it from `compiler_builtins`, which resplice does not \
                         read. Rebuild the replacement crate with the atomic inlined \
                         instead: RUSTFLAGS=\"-C target-feature=+lse\" when the \
                         machine the target runs on has the ARMv8.1 LSE atomics, or \
                         RUSTFLAGS=\"-C target-feature=-outline-atomics\" for an \
                         LL/SC loop that runs on any aarch64",
                        name = s.name,
                    );
                }
                if let Some(what) = compiler_builtins_helper(s.name) {
                    return anyhow!(
                        "unresolved external symbol {name:?}: no member of the rlib \
                         defines it, and the target neither defines nor imports it. \
                         Nothing in the replacement crate has to call {name:?} for \
                         this to happen: it is a compiler runtime helper, which rustc \
                         calls for {what}, leaving the linker to take it from \
                         `compiler_builtins`, which resplice does not read. Do the \
                         arithmetic in operations the CPU has instructions for (split a \
                         128-bit value into 64-bit halves, replace `powi` with a \
                         multiplication loop), or define it in the replacement crate as \
                         `#[unsafe(no_mangle)] pub extern \"C\" fn {name}(..)` written \
                         in those narrower operations -- one written with the same \
                         operation compiles into a call to itself",
                        name = s.name,
                    );
                }
                if let Some(what) = libm_routine(s.name) {
                    return anyhow!(
                        "unresolved external symbol {name:?}: no member of the rlib \
                         defines it, and the target neither defines nor imports it. \
                         It is a C math library (libm) routine, which rustc calls for \
                         {what}, leaving the linker to take it from libm, which \
                         resplice does not read. Compute the value without it (a \
                         polynomial over the range the splice needs, say), or define \
                         it in the replacement crate as `#[unsafe(no_mangle)] pub \
                         extern \"C\" fn {name}(..)` with the C signature, written \
                         without the operation it implements -- one written with it \
                         compiles into a call to itself. The `libm` crate's source for \
                         it can be copied in, but not depended on: resplice reads only \
                         the replacement crate's own rlib",
                        name = s.name,
                    );
                }
                if let Some(hint) = std_symbol_hint(s.name) {
                    return anyhow!(
                        "unresolved external symbol {:?}: no member of the rlib defines \
                         it, and the target neither defines nor imports it. A splice can \
                         only reach what its own rlib was compiled from, or a symbol the \
                         target itself provides, and the precompiled standard library \
                         is neither. {hint}",
                        s.name
                    );
                }
                if let Some(krate) = rust_crate_of(s.name) {
                    return anyhow!(
                        "unresolved external symbol {name:?}: no member of the rlib \
                         defines it, and the target neither defines nor imports it. It \
                         is an item of the crate `{krate}`, which the replacement crate \
                         depends on, and resplice reads only the replacement crate's own \
                         rlib, never a dependency's. Move the item into the replacement \
                         crate, or mark it `#[inline]` in `{krate}` and build with \
                         `--release`: a release build compiles an `#[inline]` or \
                         generic function into every crate that calls it, so the copy \
                         lands in the replacement crate's rlib. A `static` has no such \
                         copy and has to be moved",
                        name = s.name,
                    );
                }
                anyhow!(
                    "unresolved external symbol {:?}: no member of the rlib defines \
                     it, and the target neither defines nor imports it. A splice can \
                     only reach what its own rlib was compiled from, or a symbol the \
                     target itself provides; a precompiled `core`/`std` (or any other \
                     crate's) rlib is not read, so the `core::panicking` entry points \
                     a bounds check, an overflow check or an `unwrap` compiles into \
                     cannot be resolved either",
                    s.name
                )
            })
        } else if s.place == object::SymbolSection::Absolute {
            // `SHN_ABS`: a link-time constant, which is the one thing left
            // whose `st_value` is usable as it stands.
            Ok(s.value)
        } else if s.place == object::SymbolSection::Common {
            // `SHN_COMMON` is a *request* for space rather than a definition:
            // `st_value` holds the alignment the symbol wants and `st_size`
            // how much of it, and a linker is expected to allocate the object
            // itself. `resplice` allocates nothing, and `object` reports a
            // common symbol's address as 0 so the alignment is not mistaken
            // for one -- which is exactly the value that got written, leaving
            // the splice reading or writing through a null pointer.
            //
            // rustc emits no common symbols, but an rlib is not only rustc's
            // output: a replacement crate that compiles a C helper has those
            // objects bundled into the same archive, and a file-scope `int x;`
            // compiled with `-fcommon` is a common symbol.
            bail!(
                "the rlib defines {:?} as a common symbol (SHN_COMMON), which asks a \
                 linker to allocate space for it rather than giving it an address. \
                 resplice allocates none, so the reference would resolve to address 0 \
                 and the patched binary would dereference a null pointer. Give the \
                 symbol a definition with storage -- in C that means an initializer, \
                 or `-fno-common` (the default since GCC 10)",
                s.name
            )
        } else {
            // Everything else: an `SHN_XINDEX` whose `.symtab_shndx` table is
            // missing or out of range, one of the reserved indices between
            // `SHN_LORESERVE` and `SHN_HIRESERVE`, and the `SHN_ABS` of an
            // `STT_FILE` entry (a source file name, not a definition). There is
            // no section to resolve against and `st_value` is still a
            // section-relative offset, so writing it as it stands pointed the
            // reference at an arbitrary low address.
            let shndx = match s.place {
                object::SymbolSection::None => "names no section at all",
                _ => {
                    "is reserved or unresolvable (at or above SHN_LORESERVE, or an \
                     SHN_XINDEX with no .symtab_shndx table to read it from)"
                }
            };
            bail!(
                "the rlib defines {:?} with an `st_shndx` that {shndx}, so resplice \
                 cannot resolve it: its value {:#x} is neither an offset into a \
                 section it could inject nor an address a reference can be pointed at",
                s.name,
                s.value
            )
        }
    };

    // Fill each synthesized GOT slot with its resolved symbol address (done in
    // its own pass so the field-writing loop below can borrow `blob` freely).
    for (sym, &(_, goff)) in got.iter() {
        let s = resolve(sym)?;
        endian.write_uint(&mut blob[..], goff, got_width, s);
    }

    // A position-independent target is mapped at a base chosen at run time, so
    // the only references that keep working are the ones whose field holds a
    // displacement rather than an address. See
    // [`Binary::is_position_independent`] and the refusal in the loop below.
    let pie = target.is_position_independent();

    // Apply relocations for every included section. A splice that fits is
    // relocated into a private buffer and patched into `[begin, end)` later;
    // everything else (referenced sections, oversized splices) is relocated in
    // place inside the injected blob.
    for si in included() {
        let sec = &secs[si];
        let site_base = sec_va[si];
        // Everything laid out into the blob above -- referenced sections and
        // oversized splices alike -- is relocated there in place; a splice that
        // was never laid out is the one that fits its region, and is relocated
        // in a private buffer. (Scanning `oversized` for that answer instead
        // cost a linear search per included section.)
        let bo = inj_blob_off.get(si).copied();
        let is_fit_splice = sec.splice.is_some() && bo.is_none();

        let mut out = if is_fit_splice { sec.bytes.to_vec() } else { Vec::new() };
        let relocs = &rels[sec.relocs.clone()];

        // The loader's own writes into this splice's region, and which of them
        // a pointer stored by the splice has taken over. Empty for nearly
        // every section: code has no dynamic relocations, and neither does the
        // data of a target linked at fixed addresses.
        let slots: &[LoaderSlot] = match sec.splice {
            Some((begin, end)) if !loader_slots.is_empty() => {
                let lo = loader_slots
                    .partition_point(|s| s.addr.saturating_add(word as u64) <= begin);
                let hi = loader_slots.partition_point(|s| s.addr < end);
                &loader_slots[lo..hi]
            }
            _ => &[],
        };
        let mut taken = vec![false; slots.len()];

        for r in relocs {
            // Both the resolution and the encoding below can fail, and neither
            // message is actionable without knowing which splice (or which of
            // its helpers) carries the reference.
            let context = || {
                let sym = &syms[r.sym];
                // A section symbol has no name of its own, and rustc relocates
                // against one for most of what a splice reaches -- every
                // `static` and every helper gets a section to itself, and the
                // reference is to that section rather than to the symbol. An
                // empty name said nothing about what the reference was to, so
                // fall back to naming the section it resolves into.
                let what = if sym.name.is_empty() {
                    sym.section
                        .filter(|&secj| secs.get(secj).is_some())
                        .map(|secj| sec_name(objs, secj))
                        .unwrap_or("<unnamed symbol>")
                } else {
                    sym.name
                };
                format!("relocation against {what:?} in {:?}", sec_name(objs, si))
            };
            let p = site_base + r.offset;
            let a = if r.has_implicit { 0 } else { r.addend };
            let mut r_type = r.r_type;

            // A GOT reference to a symbol the target has a GOT slot for loads
            // through that slot. The field holds the slot's address and never
            // the symbol's, so there is nothing to resolve -- and nothing to
            // resolve *to* when the target imports the symbol rather than
            // defining it -- and nothing to relax: the slot is the target's
            // own, filled in by the loader wherever the image lands.
            if let Some(slot) = arch::needs_got(arch, r_type)
                .then(|| target_got(r.sym))
                .flatten()
            {
                let buf: &mut [u8] = match bo {
                    Some(bo) => &mut blob[bo..bo + sec.bytes.len()],
                    None => &mut out,
                };
                arch::apply(
                    arch,
                    endian,
                    r_type,
                    buf,
                    r.offset as usize,
                    0,
                    a,
                    p,
                    Some(slot),
                    r.has_implicit,
                    None,
                )
                .with_context(context)?;
                continue;
            }

            let s = resolve(r.sym).with_context(context)?;
            // A `bl` to a Thumb function is turned into a `blx` (see
            // `arch::apply`), which ARMv4T does not have. A linker gets there
            // through an interworking veneer instead, and resplice builds
            // none: on that CPU the `blx` it would write is an undefined
            // instruction.
            if arch == Architecture::Arm
                && s & 1 != 0
                && arch::is_arm_branch(r_type)
                && arm_lacks_blx(&objs[si.0])
            {
                return Err(anyhow!(
                    "this branches to Thumb (T32) code -- the callee's address {s:#x} has \
                     bit 0 set, which marks a Thumb function -- and from A32 code that \
                     takes a `blx`, which the CPU the replacement crate was compiled for \
                     does not have (its build attributes name ARMv4T or older). A linker \
                     reaches the function through an interworking veneer, which resplice \
                     does not build. Call it through a pointer instead \
                     (`core::hint::black_box(f as unsafe extern \"C\" fn(_) -> _)(x)`), \
                     which rustc compiles into a `bx` that switches"
                ))
                .with_context(context);
            }
            // The slot synthesized for this symbol, when this reference is one
            // of those that go through it. A symbol can be reached through the
            // GOT in one place and directly in another (a function whose
            // address is taken and which is also called), and the slot is none
            // of the direct reference's business: going by the symbol alone
            // had a position-independent target refuse that call as a GOT
            // reference it could not relax.
            let mut got_va = arch::needs_got(arch, r_type)
                .then(|| got.get(r.sym).map(|&(gva, _)| gva))
                .flatten();

            // A pointer a `static` splice stores in a word the target already
            // relocates. When that relocation is relative to the load base, it
            // is kept and made to produce this address instead; see
            // [`loader_overwrites`]. An `SHN_ABS` symbol is a constant, not an
            // address, and must not have a load base added to it.
            let on_slot = (!slots.is_empty()
                && is_fit_splice
                && !sec.code
                && Some(r.r_type) == pointer)
            .then(|| slots.iter().position(|slot| slot.addr == p))
            .flatten();
            let retarget = on_slot.filter(|&i| {
                let sym = &syms[r.sym];
                slots[i].fill != LoaderFill::Other && (sym.section.is_some() || sym.undefined)
            });

            // An absolute address baked into a position-independent target is
            // wrong by its load base, and there is nothing left to correct it:
            // the dynamic relocations that would have done so were emitted when
            // the target was linked, and `resplice` adds none. The patched
            // binary dereferences a link-time offset instead -- a `static`
            // holding a reference reads from the bottom of the address space --
            // and `resplice` reports a successful splice.
            //
            // A symbol that is not an address at all is exempt: an `SHN_ABS`
            // symbol (no section, not undefined) is a link-time constant and
            // means the same wherever the image lands.
            // One lookup for both halves of the test, and none at all unless
            // the target is position-independent: `syms` is the linker's
            // hottest table, and a PIE target -- what `cc` and every other
            // mainstream toolchain produce by default -- used to ask it for
            // the same symbol twice more for every relocation in the closure.
            if pie && {
                let sym = &syms[r.sym];
                sym.section.is_some() || sym.undefined
            } {
                // Not a pointer stored in a word the loader fills in: that
                // one either has the target's relocation to correct it, or is
                // refused below for what the loader does there instead.
                if arch::writes_absolute_address(arch, r.r_type) && on_slot.is_none() {
                    let name = sec_name(objs, si);
                    let location = panic_location(
                        name,
                        sec,
                        relocs,
                        |sym| {
                            let s = &syms[sym];
                            Some((secs.get(s.section?)?, s.value))
                        },
                        if is_64 { 8 } else { 4 },
                        endian,
                    );
                    let remedy = if sec.code {
                        CODE_ADDRESS_REMEDY.to_string()
                    } else if is_switch_table(name) {
                        SWITCH_TABLE_REMEDY.to_string()
                    } else if let Some(at) = location {
                        panic_location_remedy(&at)
                    } else if is_vtable(
                        name,
                        sec,
                        relocs,
                        |sym| {
                            syms[sym]
                                .section
                                .and_then(|id| secs.get(id))
                                .is_some_and(|s| s.code)
                        },
                        if is_64 { 8 } else { 4 },
                        endian,
                    ) {
                        VTABLE_REMEDY.to_string()
                    } else {
                        "keep addresses out of the data the splice reaches. What \
                         stores one is a `static` holding a reference, a `&str`, a \
                         function pointer, or a table of any of those -- index a \
                         byte array rather than a slice of references"
                            .to_string()
                    };
                    return Err(absolute_in_pie(
                        &format!(
                            "relocation type {} writes the absolute address {s:#x}",
                            r.r_type.0
                        ),
                        &remedy,
                    ))
                    .with_context(context);
                }
                // A GOT slot holds an absolute address, so a GOT reference is
                // relaxed into the PC-relative form a static linker produces
                // for a symbol that cannot be preempted (`mov rax, [rip+got]`
                // -> `lea rax, [rip+sym]`, `adrp`+`ldr` -> `adrp`+`add`). A
                // symbol the target itself reaches through its GOT -- the way a
                // shared library reaches a global another module may preempt --
                // went through the target's slot above instead, so what is left
                // is bound where it was found. This is what lets a
                // splice read or write a global of a PIE target: rustc reaches
                // an `extern` static through the GOT whatever the relocation
                // model. Only a form `arch::relax_got` does not recognise is
                // still refused.
                if got_va.is_some() {
                    let buf: &mut [u8] = match bo {
                        Some(bo) => &mut blob[bo..bo + sec.bytes.len()],
                        None => &mut out,
                    };
                    if let Some(relaxed) =
                        arch::relax_got(arch, endian, r_type, a, buf, r.offset as usize)
                    {
                        r_type = relaxed;
                        got_va = None;
                    }
                }
                if got_va.is_some() {
                    return Err(absolute_in_pie(
                        &format!(
                            "this reference goes through a GOT slot resplice \
                             synthesizes in the injected segment, which holds the \
                             absolute address {s:#x}, and relocation type {} is not \
                             on an instruction resplice knows how to relax into a \
                             PC-relative one",
                            r_type.0
                        ),
                        "avoid the indirection: rustc routes a reference through \
                         the GOT when its definition is in another codegen unit, \
                         so moving the definition into the module the splice is \
                         written in makes the reference PC-relative",
                    ))
                    .with_context(context);
                }
            }
            let pair_lo = if arch::is_mips_hi16(arch, r.r_type) && r.has_implicit {
                find_pair_lo(arch, sec, relocs, r.sym, endian)
            } else {
                None
            };

            // Hand the encoder exactly this section's bytes. Slicing only from
            // `bo` would let a relocation whose offset lies past the end of its
            // own section quietly rewrite whichever section follows it in the
            // injected blob, and `arch::apply` would have no way to tell.
            let buf: &mut [u8] = match bo {
                Some(bo) => &mut blob[bo..bo + sec.bytes.len()],
                None => &mut out,
            };
            arch::apply(
                arch,
                endian,
                r_type,
                buf,
                r.offset as usize,
                s,
                a,
                p,
                got_va,
                r.has_implicit,
                pair_lo,
            )
            .with_context(context)?;

            if let Some(i) = retarget {
                taken[i] = true;
                if let LoaderFill::BasePlusAddend { addend_off } = slots[i].fill {
                    retargets.push(Retarget {
                        addend_off,
                        addend: endian.read_uint(&out, r.offset as usize, word),
                    });
                }
            }
        }

        if let Some((begin, end)) = sec.splice {
            if let Some(i) = taken.iter().position(|&taken| !taken) {
                return Err(loader_overwrites(
                    (begin, end),
                    sec.code,
                    &slots[i],
                    word as u64,
                    pointer.is_some(),
                ));
            }
            if is_fit_splice {
                patches.push(Patch {
                    begin,
                    end,
                    code: out,
                    offset: splice_off[si],
                    trampoline: false,
                });
            }
        }
    }

    // Emit a trampoline for each oversized splice: an unconditional jump from
    // `begin` to the relocated code now living in the injected segment.
    for &si in &oversized {
        let (begin, end) = secs[si].splice.unwrap();
        let dest = sec_va[si];
        let jump = target.jump_bytes(begin, dest)?;
        if jump.len() > (end - begin) as usize {
            return Err(anyhow!(
                "region {begin:#x}..{end:#x} is too small for a {}-byte trampoline jump",
                jump.len()
            ));
        }
        patches.push(Patch {
            begin,
            end,
            code: jump,
            offset: splice_off[si],
            trampoline: true,
        });
    }

    Ok(has_code)
}

/// Refuse an alignment the injected segment cannot give a section it holds.
///
/// `sh_addralign` is read straight out of the rlib and was taken on trust, as
/// both a power of two and a sane magnitude. It is neither by construction:
///
/// - A value that is not a power of two makes [`pad_to`]'s mask round to
///   something that is not a multiple of it at all, so the section is laid out
///   *misaligned* while every reference to it is relocated to that address.
/// - A huge value (`u64::MAX`, from a damaged or hand-made rlib) overflowed the
///   `len + align - 1` the padding was computed with. Wrapped, that rounded the
///   blob *down*: `Vec::resize` then truncated away the sections already laid
///   out, the next one was written over their offsets, and every reference to
///   them was relocated to an address now holding someone else's bytes. The
///   patched binary read the wrong data -- reported as a successful splice.
///
/// Only an alignment the base itself has can be honoured, since a section's
/// address is `base + offset`: the segment is mapped wherever
/// [`Binary::injected_base`] puts it, and that address is only ever checked
/// against the target's page size.
///
/// The section's name is only read for the diagnostic (see [`sec_name`]), so
/// the passing case -- every section rustc emits -- never looks it up.
fn check_align(name: impl FnOnce() -> String, align: u64, base: u64) -> Result<()> {
    if !align.is_power_of_two() {
        bail!(
            "section {:?} declares an alignment of {align:#x}, which is not a \
             power of two; ELF requires `sh_addralign` to be one, and laying the \
             section out to anything else would leave it misaligned at an address \
             every reference to it is resolved against",
            name()
        );
    }
    if base % align != 0 {
        bail!(
            "section {:?} needs {align:#x}-byte alignment, but the injected \
             segment is mapped at {base:#x}, which is not a multiple of it -- a \
             section placed at `base + offset` cannot be given an alignment the base \
             does not already have; choose an --inject-base aligned to {align:#x}",
            name()
        );
    }
    Ok(())
}

/// Pad `blob` with zeroes so its length is a multiple of `align`.
///
/// Checked, rather than [`crate::align_up`]'s mask: `align` comes from a section
/// header of an arbitrary rlib, and for a huge one even the saturated
/// `len + align - 1` masks back down below `len`, rounding the blob down instead
/// of up and silently truncating the sections already laid out. See
/// [`check_align`], which refuses such an alignment before this runs.
fn pad_to(blob: &mut Vec<u8>, align: u64) -> Result<()> {
    let aligned = (blob.len() as u64)
        .checked_next_multiple_of(align)
        .filter(|&len| len <= isize::MAX as u64)
        .ok_or_else(|| {
            anyhow!(
                "padding the injected segment out from {} bytes to a multiple of \
                 {align:#x} does not fit in memory",
                blob.len()
            )
        })?;
    blob.resize(aligned as usize, 0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGET_BASE: u64 = 0x400000;
    const SPLICE_VA: u64 = 0x401000;
    const FILE_LEN: usize = 0x2000;
    /// Deterministic base for the injected segment given the crafted target
    /// (max PT_LOAD vaddr 0x402000, aligned up + one page gap).
    const INJECT_BASE: u64 = 0x403000;

    /// Build a minimal but goblin-parseable ELF64 executable with one R+X
    /// `PT_LOAD` mapping the whole file at `0x400000` and one `PT_NOTE` (for
    /// `inject_segment` to convert). The splice region lives at `SPLICE_VA`.
    fn crafted_target() -> Vec<u8> {
        let mut d = vec![0u8; FILE_LEN];
        d[..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        d[4] = 2; // ELFCLASS64
        d[5] = 1; // ELFDATA2LSB
        d[6] = 1; // EV_CURRENT
        let w16 = |d: &mut [u8], at: usize, v: u16| d[at..at + 2].copy_from_slice(&v.to_le_bytes());
        let w32 = |d: &mut [u8], at: usize, v: u32| d[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let w64 = |d: &mut [u8], at: usize, v: u64| d[at..at + 8].copy_from_slice(&v.to_le_bytes());
        w16(&mut d, 0x10, 2); // e_type = ET_EXEC
        w16(&mut d, 0x12, 0x3e); // e_machine = EM_X86_64
        w32(&mut d, 0x14, 1); // e_version
        w64(&mut d, 0x18, SPLICE_VA); // e_entry
        w64(&mut d, 0x20, 64); // e_phoff
        w16(&mut d, 0x34, 64); // e_ehsize
        w16(&mut d, 0x36, 56); // e_phentsize
        w16(&mut d, 0x38, 2); // e_phnum

        // PT_LOAD covering the whole file at 0x400000 (R+X).
        let ph = 64;
        w32(&mut d, ph, 1); // PT_LOAD
        w32(&mut d, ph + 4, 5); // R|X
        w64(&mut d, ph + 8, 0); // p_offset
        w64(&mut d, ph + 16, TARGET_BASE); // p_vaddr
        w64(&mut d, ph + 24, TARGET_BASE); // p_paddr
        w64(&mut d, ph + 32, FILE_LEN as u64); // p_filesz
        w64(&mut d, ph + 40, FILE_LEN as u64); // p_memsz
        w64(&mut d, ph + 48, 0x1000); // p_align

        // PT_NOTE (contents irrelevant; only the phdr slot matters).
        let ph = 64 + 56;
        w32(&mut d, ph, 4); // PT_NOTE
        w32(&mut d, ph + 4, 4); // R
        w64(&mut d, ph + 8, 0x100); // p_offset
        w64(&mut d, ph + 16, TARGET_BASE + 0x100);
        w64(&mut d, ph + 24, TARGET_BASE + 0x100);
        w64(&mut d, ph + 32, 0x20);
        w64(&mut d, ph + 40, 0x20);
        w64(&mut d, ph + 48, 4);

        // Original bytes at the splice site (int3 fill) so we can see them change.
        for b in &mut d[0x1000..0x1000 + 0x20] {
            *b = 0xcc;
        }
        d
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "resplice_link_{tag}_{}_{:p}.bin",
            std::process::id(),
            &tag
        ))
    }

    fn load(bytes: &[u8]) -> Binary {
        let path = temp_path("target");
        fs::write(&path, bytes).unwrap();
        let bin = Binary::load(&path).unwrap();
        fs::remove_file(&path).ok();
        bin
    }

    /// Wrap several object members in a minimal GNU `ar` archive, in the order
    /// given -- which is the order `link_rlib` reads them in.
    fn ar_wrap_many(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::from(&b"!<arch>\n"[..]);
        for (name, data) in members {
            let mut header = format!("{:<16}", format!("{name}/"));
            header.push_str(&format!(
                "{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
                0,
                0,
                0,
                "644",
                data.len()
            ));
            assert_eq!(header.len(), 60);
            out.extend_from_slice(header.as_bytes());
            out.extend_from_slice(data);
            if data.len() % 2 == 1 {
                out.push(b'\n');
            }
        }
        out
    }

    /// Wrap object bytes in a minimal GNU `ar` archive.
    fn ar_wrap(name: &str, data: &[u8]) -> Vec<u8> {
        ar_wrap_many(&[(name, data)])
    }

    #[test]
    fn test_va_to_offset() {
        let bin = load(&crafted_target());
        assert_eq!(bin.va_to_offset(SPLICE_VA).unwrap(), 0x1000);
        assert_eq!(bin.va_to_offset(TARGET_BASE).unwrap(), 0);
        assert!(bin.va_to_offset(0x500000).is_err());
        assert_eq!(bin.injected_base().unwrap(), INJECT_BASE);
    }

    #[test]
    fn test_inject_segment_converts_note() {
        use goblin::elf::program_header::{PT_LOAD, PT_NOTE};
        let mut bin = load(&crafted_target());
        let base = bin.injected_base().unwrap();
        let payload = [0xde, 0xad, 0xbe, 0xef, 0x11, 0x22];
        bin.inject_segment(base, &payload).unwrap();

        let elf = goblin::elf::Elf::parse(bin.data()).unwrap();
        // The PT_NOTE was consumed; a PT_LOAD now maps our payload at `base`.
        assert!(!elf.program_headers.iter().any(|ph| ph.p_type == PT_NOTE));
        let seg = elf
            .program_headers
            .iter()
            .find(|ph| ph.p_type == PT_LOAD && ph.p_vaddr == base)
            .expect("injected PT_LOAD");
        assert_eq!(seg.p_filesz, payload.len() as u64);
        let off = seg.p_offset as usize;
        assert_eq!(&bin.data()[off..off + payload.len()], &payload);
    }

    const HELPER_CODE: [u8; 6] = [0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]; // mov eax,42; ret
    // A 13-byte splice: call rel32 (operand@1); lea rax,[rip+d32] (operand@8); ret.
    const SPLICE_CODE: [u8; 13] = [
        0xe8, 0, 0, 0, 0, // call helper
        0x48, 0x8d, 0x05, 0, 0, 0, 0, // lea rax, [rip + TABLE]
        0xc3, // ret
    ];

    fn table_data() -> [u8; 16] {
        std::array::from_fn(|i| (i as u8) + 1)
    }

    /// Build an rlib with a splice covering `[SPLICE_VA, splice_end)` that calls
    /// a `helper` (PLT32, section symbol) and reads a `TABLE` (PC32, data
    /// symbol). Both referenced sections must be pulled in and injected.
    fn build_rlib(splice_end: u64) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);

        let helper_sec = obj.add_section(vec![], b".text.helper".to_vec(), SectionKind::Text);
        obj.append_section_data(helper_sec, &HELPER_CODE, 1);
        let helper_sym = obj.section_symbol(helper_sec);

        let table = table_data();
        let rodata = obj.add_section(vec![], b".rodata.table".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(rodata, &table, 1);
        let table_sym = obj.add_symbol(Symbol {
            name: b"TABLE".to_vec(),
            value: 0,
            size: table.len() as u64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: WSection::Section(rodata),
            flags: SymbolFlags::None,
        });

        let name = format!(".rspl.{SPLICE_VA:x}.{splice_end:x}").into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, &SPLICE_CODE, 16);
        for (offset, symbol, r_type) in [
            (1, helper_sym, object::elf::R_X86_64_PLT32),
            (8, table_sym, object::elf::R_X86_64_PC32),
        ] {
            obj.add_relocation(
                rspl,
                Relocation {
                    offset,
                    symbol,
                    addend: -4,
                    flags: RelocationFlags::Elf { r_type },
                },
            )
            .unwrap();
        }

        ar_wrap("splice.o", &obj.write().unwrap())
    }

    fn run_link(rlib: &[u8]) -> (Binary, Vec<Applied>) {
        run_link_on(&crafted_target(), "rlib", rlib)
    }

    /// [`run_link`] against a target of the caller's choosing.
    fn run_link_on(target: &[u8], tag: &str, rlib: &[u8]) -> (Binary, Vec<Applied>) {
        let rlib_path = temp_path(tag);
        fs::write(&rlib_path, rlib).unwrap();
        let mut bin = load(target);
        let applied = link_rlib(&mut bin, &rlib_path).unwrap();
        fs::remove_file(&rlib_path).ok();
        (bin, applied)
    }

    /// The crafted target marked position-independent, which is what every
    /// mainstream toolchain emits by default. `e_type` is the first field after
    /// the 16-byte identifier in both ELF classes.
    fn crafted_pie_target() -> Vec<u8> {
        let mut d = crafted_target();
        d[0x10..0x12].copy_from_slice(&goblin::elf::header::ET_DYN.to_le_bytes());
        d
    }

    /// Read the resolved call/lea targets out of a copy of `SPLICE_CODE` at file
    /// offset `code_off` (whose site is at virtual address `site_va`) and assert
    /// they point at the injected helper code and table data.
    fn assert_refs_resolved(bin: &Binary, code_off: usize, site_va: u64) {
        let d = bin.data();
        assert_eq!(d[code_off], 0xe8, "call opcode");
        assert_eq!(d[code_off + 5], 0x48, "lea opcode");

        let d1 = i32::from_le_bytes(d[code_off + 1..code_off + 5].try_into().unwrap());
        let helper_va = (site_va as i64 + 1 + 4 + d1 as i64) as u64;
        let d2 = i32::from_le_bytes(d[code_off + 8..code_off + 12].try_into().unwrap());
        let table_va = (site_va as i64 + 8 + 4 + d2 as i64) as u64;

        assert!(helper_va >= INJECT_BASE, "helper not in injected segment");
        assert!(table_va >= INJECT_BASE, "table not in injected segment");
        let hoff = bin.va_to_offset(helper_va).unwrap();
        assert_eq!(&bin.data()[hoff..hoff + HELPER_CODE.len()], &HELPER_CODE);
        let toff = bin.va_to_offset(table_va).unwrap();
        assert_eq!(&bin.data()[toff..toff + table_data().len()], &table_data());
    }

    #[test]
    fn test_link_rlib_resolves_call_and_data_refs() {
        // Region (0x20) comfortably holds the 13-byte splice: patched directly.
        let (bin, applied) = run_link(&build_rlib(SPLICE_VA + 0x20));

        assert_eq!(applied.len(), 1);
        assert!(!applied[0].trampoline);
        assert_eq!((applied[0].begin, applied[0].end), (SPLICE_VA, SPLICE_VA + 0x20));

        // Patched directly at file offset 0x1000 (VA 0x401000).
        assert_refs_resolved(&bin, 0x1000, SPLICE_VA);
    }

    #[test]
    fn test_link_rlib_trampolines_oversized_splice() {
        // Region is only 8 bytes — smaller than the 13-byte splice — so the code
        // is relocated into the injected segment and reached via a jump.
        let (bin, applied) = run_link(&build_rlib(SPLICE_VA + 8));

        assert_eq!(applied.len(), 1);
        assert!(applied[0].trampoline);
        assert_eq!((applied[0].begin, applied[0].end), (SPLICE_VA, SPLICE_VA + 8));

        let d = bin.data();
        // A `jmp rel32` sits at the splice site, with the rest NOP-filled.
        assert_eq!(d[0x1000], 0xe9, "jmp opcode");
        assert_eq!(&d[0x1005..0x1008], &[0x90, 0x90, 0x90], "NOP fill");

        // The jump lands on the relocated code inside the injected segment.
        let disp = i32::from_le_bytes(d[0x1001..0x1005].try_into().unwrap());
        let dest = (SPLICE_VA as i64 + 5 + disp as i64) as u64;
        assert!(dest >= INJECT_BASE, "trampoline target not in injected segment");

        // The relocated splice's own references are resolved at its new home.
        let code_off = bin.va_to_offset(dest).unwrap();
        assert_refs_resolved(&bin, code_off, dest);
    }

    /// A splice's helpers and `static`s do not have to live in the same object
    /// member the splice does. rustc compiles a crate into one object per
    /// codegen unit, split along module boundaries, so a `#[Splice]` in one
    /// module and the `fn` it calls in another land in different members of
    /// the rlib and reference each other through an undefined symbol.
    ///
    /// Resolution used to stop at the member being linked -- and members
    /// carrying no splice section of their own were not even read -- so such a
    /// reference was reported as an `unresolved external symbol` naming the
    /// crate's *own* helper. Any replacement crate whose splices and helpers
    /// were not all in one module failed to link, which `cargo build` (256
    /// codegen units) made almost unavoidable.
    #[test]
    fn test_link_rlib_resolves_refs_across_archive_members() {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        // The member holding the splice. Both of its references are undefined
        // here: nothing in this object defines them.
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, &SPLICE_CODE, 16);
        for (offset, sym_name, kind, r_type) in [
            (1u64, "helper", SymbolKind::Text, object::elf::R_X86_64_PLT32),
            (8, "TABLE", SymbolKind::Data, object::elf::R_X86_64_PC32),
        ] {
            let symbol = obj.add_symbol(Symbol {
                name: sym_name.as_bytes().to_vec(),
                value: 0,
                size: 0,
                kind,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: WSection::Undefined,
                flags: SymbolFlags::None,
            });
            obj.add_relocation(
                rspl,
                Relocation {
                    offset,
                    symbol,
                    addend: -4,
                    flags: RelocationFlags::Elf { r_type },
                },
            )
            .unwrap();
        }
        let splice_member = obj.write().unwrap();

        // The member that got the other module: it defines both of them, and
        // carries no splice of its own.
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text = obj.add_section(vec![], b".text.helper".to_vec(), SectionKind::Text);
        obj.append_section_data(text, &HELPER_CODE, 1);
        let table = table_data();
        let rodata = obj.add_section(vec![], b".rodata.table".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(rodata, &table, 1);
        for (sym_name, kind, section, size) in [
            ("helper", SymbolKind::Text, text, HELPER_CODE.len()),
            ("TABLE", SymbolKind::Data, rodata, table.len()),
        ] {
            obj.add_symbol(Symbol {
                name: sym_name.as_bytes().to_vec(),
                value: 0,
                size: size as u64,
                kind,
                // What rustc gives a cross-codegen-unit definition: global
                // binding, hidden visibility.
                scope: SymbolScope::Linkage,
                weak: false,
                section: WSection::Section(section),
                flags: SymbolFlags::None,
            });
        }
        let helper_member = obj.write().unwrap();

        // The splice comes first, so the definitions sit in a member the
        // linker has not reached yet when it reads the references.
        let rlib = ar_wrap_many(&[("splice.o", &splice_member), ("helper.o", &helper_member)]);
        let (bin, applied) = run_link(&rlib);

        assert_eq!(applied.len(), 1);
        assert!(!applied[0].trampoline);
        // Both references point into the injected segment, at the helper code
        // and table bytes pulled in from the other member.
        assert_refs_resolved(&bin, 0x1000, SPLICE_VA);
    }

    /// A reference that neither the rlib nor the target can satisfy is an
    /// error, and the message has to name the splice it came from: the symbol
    /// alone is a mangled `core` path for anything that can panic (a bounds
    /// check, an overflow check, an `unwrap`), which says nothing about which
    /// of a crate's splices needs rewriting.
    #[test]
    fn test_link_rlib_reports_unresolved_reference_with_its_splice() {
        let msg = unresolved_call_err("rlib_unresolved", "nowhere_to_be_found");
        assert!(msg.contains("unresolved external symbol"), "message was {msg:?}");
        assert!(msg.contains("nowhere_to_be_found"), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
    }

    /// rustc calls `memcpy` and friends on its own, for copies and fills too
    /// large to inline, so a splice can fail on a symbol its source never
    /// mentions. The error has to say where the call came from and how to
    /// supply the routine, rather than point at `core::panicking`.
    #[test]
    fn test_link_rlib_explains_unresolved_compiler_libcall() {
        let msg = unresolved_call_err("rlib_memcpy", "memcpy");
        assert!(msg.contains("unresolved external symbol \"memcpy\""), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert!(msg.contains("rustc emits the call itself"), "message was {msg:?}");
        assert!(msg.contains("extern \"C\" fn memcpy"), "message was {msg:?}");
        assert!(!msg.contains("core::panicking"), "message was {msg:?}");
    }

    /// LLVM turns a hand-written loop over a C string into a call to
    /// `strlen`, which a target that measures no string of its own does not
    /// import. The error has to say the loop is where the call came from.
    #[test]
    fn test_link_rlib_explains_unresolved_strlen_idiom() {
        let msg = unresolved_call_err("rlib_strlen", "strlen");
        assert!(msg.contains("unresolved external symbol \"strlen\""), "message was {msg:?}");
        assert!(msg.contains("rustc emits the call itself"), "message was {msg:?}");
        assert!(msg.contains("NUL terminator"), "message was {msg:?}");
        assert!(msg.contains("extern \"C\" fn strlen"), "message was {msg:?}");
        assert!(!msg.contains("core::panicking"), "message was {msg:?}");
    }

    /// LLVM turns `printf("%s\n", s)` into `puts(s)`, which a target that does
    /// all its output through `printf` does not import. The error has to say
    /// the rewrite is LLVM's and name the crate attribute that stops it.
    #[test]
    fn test_link_rlib_explains_unresolved_stdio_rewrite() {
        let msg = unresolved_call_err("rlib_puts", "puts");
        assert!(msg.contains("unresolved external symbol \"puts\""), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert!(msg.contains("the call is LLVM's"), "message was {msg:?}");
        assert!(msg.contains("`printf`"), "message was {msg:?}");
        assert!(msg.contains("#![no_builtins]"), "message was {msg:?}");
        assert!(!msg.contains("core::panicking"), "message was {msg:?}");
        for name in ["putchar", "fputs", "fputc", "fwrite", "strcpy", "stpcpy"] {
            assert!(stdio_rewrite(name).is_some(), "{name}");
        }
        for name in ["printf", "fprintf", "sprintf", "memcpy", "strlen", "write"] {
            assert_eq!(stdio_rewrite(name), None, "{name}");
        }
    }

    /// On aarch64-linux, rustc compiles an atomic `fetch_add` into a call to
    /// an outline-atomics helper, so a splice touching any `Atomic*` fails on
    /// a symbol its source never names. The error has to name the codegen
    /// flags that inline the atomic, not point at `core::panicking` or ask for
    /// a hand-written definition.
    #[test]
    fn test_link_rlib_explains_unresolved_outline_atomic() {
        let msg = unresolved_call_err("rlib_ldadd", "__aarch64_ldadd4_relax");
        assert!(
            msg.contains("unresolved external symbol \"__aarch64_ldadd4_relax\""),
            "message was {msg:?}"
        );
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert!(msg.contains("outline-atomics helper"), "message was {msg:?}");
        assert!(msg.contains("target-feature=+lse"), "message was {msg:?}");
        assert!(msg.contains("target-feature=-outline-atomics"), "message was {msg:?}");
        assert!(!msg.contains("core::panicking"), "message was {msg:?}");
    }

    /// `u128` division compiles into a call to `__udivti3`, which only
    /// `compiler_builtins` defines, so a splice doing it fails on a symbol its
    /// source never names. The error has to say it is a runtime helper and
    /// how to avoid it, not point at `core::panicking`.
    #[test]
    fn test_link_rlib_explains_unresolved_compiler_builtins_helper() {
        let msg = unresolved_call_err("rlib_udivti3", "__udivti3");
        assert!(msg.contains("unresolved external symbol \"__udivti3\""), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert!(msg.contains("compiler runtime helper"), "message was {msg:?}");
        assert!(msg.contains("`/` or `%`"), "message was {msg:?}");
        assert!(msg.contains("extern \"C\" fn __udivti3"), "message was {msg:?}");
        assert!(!msg.contains("core::panicking"), "message was {msg:?}");
    }

    /// `%` between two floats compiles into a call to `fmod`, which a C
    /// target that does no floating point of its own does not import, so a
    /// splice doing it fails on a symbol its source never names. The error has
    /// to say it is a libm routine and what compiled into it, not point at
    /// `core::panicking`.
    #[test]
    fn test_link_rlib_explains_unresolved_libm_routine() {
        let msg = unresolved_call_err("rlib_fmod", "fmod");
        assert!(msg.contains("unresolved external symbol \"fmod\""), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert!(msg.contains("libm"), "message was {msg:?}");
        assert!(msg.contains("`%` between two floats"), "message was {msg:?}");
        assert!(msg.contains("extern \"C\" fn fmod"), "message was {msg:?}");
        assert!(!msg.contains("core::panicking"), "message was {msg:?}");
    }

    /// The math routines are recognised in both their `f64` and `f32`
    /// (`f`-suffixed) names, and neither libc's other functions nor a name
    /// that merely ends in `f` are mistaken for them.
    #[test]
    fn libm_routines_are_recognised_by_name() {
        for name in ["fmod", "fmodf"] {
            assert!(libm_routine(name).is_some_and(|w| w.contains('%')), "{name}");
        }
        for name in [
            "sin", "sinf", "pow", "powf", "expf", "atan2", "cbrt", "hypot", "log1p", "erf",
            "erff", "modf", "floorf",
        ] {
            assert!(libm_routine(name).is_some_and(|w| w.contains("float method")), "{name}");
        }
        for name in [
            "printf", "memcpy", "f", "erf_", "sprintf", "fmodff", "sinl", "__powidf2", "helper",
        ] {
            assert_eq!(libm_routine(name), None, "{name}");
        }
    }

    /// A debug build of the README's example fails on the abort-on-unwind
    /// guard, which no line of the splice asked for. The error has to name
    /// the profile setting that removes it rather than send the user looking
    /// for a bounds check, an overflow check or an `unwrap` they never wrote.
    #[test]
    fn test_link_rlib_explains_unresolved_unwind_guard() {
        let sym = "_RNvNtCsezJPv0cR1HF_4core9panicking19panic_cannot_unwind";
        let msg = unresolved_call_err("rlib_cannot_unwind", sym);
        assert!(msg.contains(&format!("unresolved external symbol \"{sym}\"")), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert!(msg.contains("abort-on-unwind guard"), "message was {msg:?}");
        assert!(msg.contains("panic = \"abort\""), "message was {msg:?}");
        assert!(!msg.contains("bounds check"), "message was {msg:?}");
    }

    /// Each reference rustc leaves into the precompiled standard library is
    /// told apart by what compiled into it, in both manglings; the names are
    /// the ones a debug and a release build of checked arithmetic, indexing,
    /// `unwrap`, `expect`, `assert!` and slice iteration leave undefined.
    /// Symbols of the target's own and libc's are not mistaken for them.
    #[test]
    fn std_symbols_are_told_apart_by_cause() {
        fn hint(name: &str) -> &'static str {
            std_symbol_hint(name).unwrap_or_else(|| panic!("no hint for {name}"))
        }
        let v0 = "_RNvNtCsezJPv0cR1HF_4core9panicking";
        let pc = "_RNvNtNtCsezJPv0cR1HF_4core9panicking11panic_const";
        for name in [
            format!("{v0}19panic_cannot_unwind"),
            format!("{v0}16panic_in_cleanup"),
            "rust_eh_personality".into(),
            "_Unwind_Resume".into(),
        ] {
            assert!(hint(&name).contains("panic = \"abort\""), "{name}");
        }
        for name in [
            format!("{pc}24panic_const_add_overflow"),
            format!("{pc}24panic_const_shl_overflow"),
            "_ZN4core9panicking11panic_const24panic_const_mul_overflow17h0123456789abcdefE".into(),
        ] {
            assert!(hint(&name).contains("overflow check"), "{name}");
            assert!(hint(&name).contains("--release"), "{name}");
        }
        for name in [
            format!("{pc}23panic_const_div_by_zero"),
            format!("{pc}24panic_const_div_overflow"),
            format!("{pc}23panic_const_rem_by_zero"),
        ] {
            assert!(hint(&name).contains("divisor"), "{name}");
            // A debug build keeps the check behind the very test the hint
            // asks for, so without `--release` the advice is already taken.
            assert!(hint(&name).contains("--release"), "{name}");
        }
        for name in [
            format!("{v0}18panic_bounds_check"),
            "_RNvNtNtCsezJPv0cR1HF_4core5slice5index16slice_index_fail".into(),
            "_ZN4core5slice5index24slice_end_index_len_fail17h0123456789abcdefE".into(),
        ] {
            assert!(hint(&name).contains("get_unchecked"), "{name}");
            // `examples/adder` masks its index, and a debug build of it still
            // fails here: the mask only removes the check once optimized.
            assert!(hint(&name).contains("--release"), "{name}");
        }
        for name in [
            "_RNvNtCsezJPv0cR1HF_4core6option13unwrap_failed",
            "_RNvNtCsezJPv0cR1HF_4core6option13expect_failed",
            "_RNvNtCsezJPv0cR1HF_4core6result13unwrap_failed",
        ] {
            assert!(hint(name).contains("`unwrap` or `expect`"), "{name}");
        }
        for name in [format!("{v0}5panic"), format!("{v0}9panic_fmt")] {
            assert!(hint(&name).contains("`assert!`"), "{name}");
        }
        // A debug build's precondition check of `get_unchecked` aborts
        // through these: telling the user to index with `get_unchecked`
        // sends them back to the code they wrote.
        for name in [
            format!("{v0}14panic_nounwind"),
            format!("{v0}18panic_nounwind_fmt"),
            "_ZN4core9panicking26panic_nounwind_nobacktrace17h0123456789abcdefE".into(),
        ] {
            assert!(hint(&name).contains("precondition check"), "{name}");
            assert!(hint(&name).contains("--release"), "{name}");
            assert!(!hint(&name).contains("Write the splice without"), "{name}");
        }
        // A debug build checks every raw pointer dereference: no rewrite of
        // the source removes the check, only the profile does.
        for name in [
            format!("{v0}30panic_null_pointer_dereference"),
            format!("{v0}36panic_misaligned_pointer_dereference"),
            "_ZN4core9panicking30panic_null_pointer_dereference17h0123456789abcdefE".into(),
        ] {
            assert!(hint(&name).contains("raw pointer"), "{name}");
            assert!(hint(&name).contains("debug-assertions = false"), "{name}");
            assert!(!hint(&name).contains("Write the splice without"), "{name}");
        }
        for name in [
            "_RNvNtCsezJPv0cR1HF_4core3str16slice_error_fail",
            "_ZN4core3str19slice_error_fail_rt17h0123456789abcdefE",
        ] {
            assert!(hint(name).contains("`char` boundaries"), "{name}");
        }
        // Panics core raises outside `core::panicking`, which a release build
        // keeps: building with `--release` is not the fix for them.
        for name in [
            "_RNvNtNtNtNtCsezJPv0cR1HF_4core5slice4sort6shared9smallsort22panic_on_ord_violation",
            "_ZN4core4cell22panic_already_borrowed17h0123456789abcdefE",
            "_RNvNtNtCsezJPv0cR1HF_4core3num14overflow_panic3add",
            "_RNvNtNtCsezJPv0cR1HF_4core3num8int_sqrt27panic_for_negative_argument",
        ] {
            assert!(hint(name).contains("stays in a release build"), "{name}");
            assert!(!hint(name).contains("--release"), "{name}");
        }
        // `core::panic` is the panic machinery, not a panic.
        for name in [
            "_RNvMNtNtCsezJPv0cR1HF_4core5panic8locationNtB2_8Location6caller",
            "_ZN60_$LT$core..panic..location..Location$u20$as$u20$core..fmt..Display$GT$3fmt17h0123456789abcdefE",
        ] {
            assert!(!hint(name).contains("stays in a release build"), "{name}");
        }
        // What a release build of `write!(w, "<{}>", n)`, `{:x}`, `{:?}` on a
        // slice and `{}` of an `f64` leaves undefined, and what a debug build
        // of a `write!` of a plain literal does: formatting machinery that no
        // profile compiles into the crate.
        for name in [
            "_RNvNtCsezJPv0cR1HF_4core3fmt5write",
            "_RNvXs9_NtNtNtCsezJPv0cR1HF_4core3fmt3num3implNtB9_7Display3fmt",
            "_RNvXse_NtNtCsezJPv0cR1HF_4core3fmt3numhNtB7_8LowerHex3fmt",
            "_RNvXs7_NtNtCsezJPv0cR1HF_4core3fmt5floatdNtB7_7Display3fmt",
            "_RNvMsa_NtCsezJPv0cR1HF_4core3fmtNtB5_9Formatter10debug_list",
            "_ZN4core3fmt5Write9write_fmt17h6426feaff5e513e0E",
            "_ZN4core3fmt9Formatter3pad17h0123456789abcdefE",
        ] {
            assert!(hint(name).contains("`core::fmt`"), "{name}");
            assert!(hint(name).contains("by hand"), "{name}");
        }
        for name in [
            "_ZN4core6option15Option$LT$T$GT$6expect17h407b4582d6c877cbE",
            "_ZN4core5slice4iter13Iter$LT$T$GT$3new17h3369ace7b57fa4e7E",
            "_ZN110_$LT$core..ops..range..RangeFrom$LT$usize$GT$$u20$as$u20$core..slice..\
             index..SliceIndex$LT$$u5b$T$u5d$$GT$$GT$5index17h4d4840dd2ed6a380E",
        ] {
            assert!(hint(name).contains("debug build"), "{name}");
        }
        for name in [
            "printf",
            "memcpy",
            "helper_c",
            "_ZN5score4main17h0123456789abcdefE",
            "_RNvCs1234_7mycrate18panic_bounds_check",
        ] {
            assert!(std_symbol_hint(name).is_none(), "{name}");
        }
    }

    /// A splice calling a function of a crate the replacement crate depends on
    /// fails, because only the replacement crate's own rlib is read. The error
    /// has to name that crate and the fix, not point at `core::panicking`.
    #[test]
    fn test_link_rlib_explains_unresolved_dependency_item() {
        let sym = "_ZN6helper4mul317he1946cfaf462b006E";
        let msg = unresolved_call_err("rlib_dep_item", sym);
        assert!(msg.contains(&format!("unresolved external symbol \"{sym}\"")), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert!(msg.contains("the crate `helper`"), "message was {msg:?}");
        assert!(msg.contains("`#[inline]`"), "message was {msg:?}");
        assert!(!msg.contains("core::panicking"), "message was {msg:?}");
    }

    /// The crate is read from the root of the path in both manglings, and
    /// anything not certainly a crate name is left to the generic message.
    #[test]
    fn rust_crate_is_read_from_the_mangled_path() {
        for (name, krate) in [
            ("_ZN6helper4mul317he1946cfaf462b006E", "helper"),
            ("_ZN9my_helper5inner3run17h0123456789abcdefE", "my_helper"),
            ("_RNvCs1234_6helper4mul3", "helper"),
            ("_RNvNtCsezJPv0cR1HF_6helper5inner3run", "helper"),
            ("_RNvC6helper4mul3", "helper"),
            ("_R0NvCs1234_6helper4mul3", "helper"),
        ] {
            assert_eq!(rust_crate_of(name), Some(krate), "{name}");
        }
        for name in [
            "printf",
            "helper",
            "_ZN",
            "_ZN99short",
            "_ZN50_$LT$helper..Foo$u20$as$u20$core..fmt..Debug$GT$3fmt17h0123456789abcdefE",
            "_RNvMCs1234_6helperNtB2_3Foo3new",
            "_RNvCs1234_u6helper4mul3",
            "_R",
        ] {
            assert_eq!(rust_crate_of(name), None, "{name}");
        }
    }

    /// The runtime helpers rustc calls are recognised by libgcc's naming
    /// scheme, and the C library functions a
    /// splice might really import are not mistaken for them.
    #[test]
    fn compiler_builtins_helpers_are_recognised_by_name() {
        let what = |name| compiler_builtins_helper(name);
        for name in ["__udivti3", "__modti3", "__divdi3", "__udivmodti4", "__aeabi_uldivmod"] {
            assert!(what(name).is_some_and(|w| w.contains('/') || w.contains("division")), "{name}");
        }
        for name in ["__floatuntidf", "__floattisf", "__fixdfti", "__fixunssfdi"] {
            assert!(what(name).is_some_and(|w| w.contains("conversion")), "{name}");
        }
        assert!(what("__powidf2").is_some_and(|w| w.contains("powi")));
        assert!(what("__muloti4").is_some_and(|w| w.contains("multiplication")));
        assert!(what("__ashlti3").is_some_and(|w| w.contains("shift")));
        assert!(what("__addtf3").is_some());
        assert!(what("__extenddftf2").is_some());
        for name in [
            "memcpy",
            "__errno_location",
            "__stack_chk_fail",
            "__libc_start_main",
            "__cxa_finalize",
            "__isoc99_sscanf",
            "__aarch64_ldadd4_relax",
            "__printf_chk",
            "__ti3",
            "__float",
            "__fixdfx",
            "__UDIVTI3",
            "__divti5",
            "__é3",
        ] {
            assert_eq!(what(name), None, "{name}");
        }
    }

    /// Link a single splice that calls `callee`, which neither the rlib nor
    /// the crafted target defines, and return the error.
    fn unresolved_call_err(tag: &str, callee: &str) -> String {
        link_err(tag, &build_rlib_call(false, callee, object::elf::R_X86_64_PLT32))
    }

    /// An rlib whose splice is a call to `callee` and a return, `callee` being
    /// left undefined for the target to provide: `call rel32; ret` with
    /// `r_type` on the call's field, or for `aarch64` the branch `r_type`
    /// belongs on and a `ret` -- `bl` (`R_AARCH64_CALL26`), `cbz w0`
    /// (`R_AARCH64_CONDBR19`) or `tbz w0, #0` (`R_AARCH64_TSTBR14`).
    fn build_rlib_call(aarch64: bool, callee: &str, r_type: RelocationType) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        // (architecture, code, offset of the call's field, addend)
        let (arch, code, offset, addend): (_, &[u8], _, _) = if aarch64 {
            let code: &[u8] = match r_type {
                object::elf::R_AARCH64_CONDBR19 => &[0, 0, 0, 0x34, 0xc0, 0x03, 0x5f, 0xd6],
                object::elf::R_AARCH64_TSTBR14 => &[0, 0, 0, 0x36, 0xc0, 0x03, 0x5f, 0xd6],
                _ => &[0, 0, 0, 0x94, 0xc0, 0x03, 0x5f, 0xd6],
            };
            (Architecture::Aarch64, code, 0, 0)
        } else {
            (Architecture::X86_64, &[0xe8, 0, 0, 0, 0, 0xc3], 1, -4)
        };
        let mut obj = Object::new(BinaryFormat::Elf, arch, Endianness::Little);
        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, code, 16);
        let symbol = obj.add_symbol(Symbol {
            name: callee.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: WSection::Undefined,
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            rspl,
            Relocation {
                offset,
                symbol,
                addend,
                flags: RelocationFlags::Elf { r_type },
            },
        )
        .unwrap();
        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// The crafted x86-64 target with its `e_machine` field changed to
    /// `EM_AARCH64` (183), so `Binary::load` classifies it as aarch64.
    fn crafted_target_aarch64() -> Vec<u8> {
        let mut d = crafted_target();
        d[0x12] = 183;
        d[0x13] = 0;
        d
    }

    /// AArch64 helper (`movz w0,#42; ret`) and splice
    /// (`bl helper; adrp x0,TABLE; add x0,x0,:lo12:TABLE; ret`).
    const A64_HELPER: [u8; 8] = [0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6];
    const A64_SPLICE: [u8; 16] = [
        0x00, 0x00, 0x00, 0x94, // bl   helper
        0x00, 0x00, 0x00, 0x90, // adrp x0, TABLE page
        0x00, 0x00, 0x00, 0x91, // add  x0, x0, :lo12:TABLE
        0xc0, 0x03, 0x5f, 0xd6, // ret
    ];

    fn build_rlib_aarch64(splice_end: u64) -> Vec<u8> {
        build_rlib_aarch64_at(SPLICE_VA, splice_end)
    }

    fn build_rlib_aarch64_at(splice_begin: u64, splice_end: u64) -> Vec<u8> {
        build_rlib_aarch64_code(
            splice_begin,
            splice_end,
            &A64_SPLICE,
            &[
                (0, false, object::elf::R_AARCH64_CALL26),
                (4, true, object::elf::R_AARCH64_ADR_PREL_PG_HI21),
                (8, true, object::elf::R_AARCH64_ADD_ABS_LO12_NC),
            ],
        )
    }

    /// An aarch64 rlib whose splice is `code`, with each of `relocs` on it as
    /// `(offset, against, type)`: against `TABLE` (a 16-byte `.rodata` symbol)
    /// when `against` is set, and against the helper's section otherwise.
    fn build_rlib_aarch64_code(
        splice_begin: u64,
        splice_end: u64,
        code: &[u8],
        relocs: &[(u64, bool, RelocationType)],
    ) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);

        let helper_sec = obj.add_section(vec![], b".text.helper".to_vec(), SectionKind::Text);
        obj.append_section_data(helper_sec, &A64_HELPER, 4);
        let helper_sym = obj.section_symbol(helper_sec);

        let table = table_data();
        let rodata = obj.add_section(vec![], b".rodata.table".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(rodata, &table, 4);
        let table_sym = obj.add_symbol(Symbol {
            name: b"TABLE".to_vec(),
            value: 0,
            size: table.len() as u64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: WSection::Section(rodata),
            flags: SymbolFlags::None,
        });

        let name = format!(".rspl.{splice_begin:x}.{splice_end:x}").into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, code, 16);
        for &(offset, against_table, r_type) in relocs {
            obj.add_relocation(
                rspl,
                Relocation {
                    offset,
                    symbol: if against_table { table_sym } else { helper_sym },
                    addend: 0,
                    flags: RelocationFlags::Elf { r_type },
                },
            )
            .unwrap();
        }
        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// Hand-written aarch64 assembly can spell an address out in a register 16
    /// bits at a time instead of forming it with `adrp`:
    ///
    /// ```text
    /// movz x0, #:abs_g2:TABLE
    /// movk x0, #:abs_g1_nc:TABLE
    /// movk x0, #:abs_g0_nc:TABLE
    /// ret
    /// ```
    ///
    /// Each of those was an "unsupported aarch64 relocation type". Linked at
    /// fixed addresses the three immediates have to add up to where `TABLE`
    /// was injected. Into a position-independent target they have to be
    /// refused instead -- the sequence is an absolute address in everything
    /// but name, and resolving it there would hand the splice a link-time
    /// offset to dereference -- and with advice about the instruction, since
    /// there is no `static` holding a reference for the user to go looking for.
    #[test]
    fn test_link_rlib_aarch64_builds_an_address_with_movz_movk() {
        const CODE: [u32; 4] = [0xd2c0_0000, 0xf2a0_0000, 0xf280_0000, 0xd65f_03c0];
        let code: Vec<u8> = CODE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let rlib = build_rlib_aarch64_code(
            SPLICE_VA,
            SPLICE_VA + 0x20,
            &code,
            &[
                (0, true, object::elf::R_AARCH64_MOVW_UABS_G2),
                (4, true, object::elf::R_AARCH64_MOVW_UABS_G1_NC),
                (8, true, object::elf::R_AARCH64_MOVW_UABS_G0_NC),
            ],
        );

        let (bin, applied) = run_link_on(&crafted_target_aarch64(), "rlib_a64_movw", &rlib);
        assert_eq!(applied.len(), 1);
        let d = bin.data();
        let mut table_va = 0u64;
        for (i, group) in [2u32, 1, 0].into_iter().enumerate() {
            let insn = u32::from_le_bytes(d[0x1000 + 4 * i..][..4].try_into().unwrap());
            // Only the immediate changes: opcode, shift and register stay.
            assert_eq!(insn & !(0xffff << 5), CODE[i], "instruction {i}: {insn:#010x}");
            table_va |= u64::from((insn >> 5) & 0xffff) << (16 * group);
        }
        assert!(table_va >= INJECT_BASE, "sequence builds {table_va:#x}, not injected data");
        let toff = bin.va_to_offset(table_va).unwrap();
        assert_eq!(&d[toff..toff + table_data().len()], &table_data());

        let mut pie = crafted_target_aarch64();
        pie[0x10..0x12].copy_from_slice(&goblin::elf::header::ET_DYN.to_le_bytes());
        let msg = link_err_on(&pie, "rlib_a64_movw_pie", &rlib);
        assert!(msg.contains("position-independent"), "message was {msg:?}");
        assert!(msg.contains("relocation type 267 writes the absolute address"), "message was {msg:?}");
        assert!(msg.contains("`adrp xN, sym`"), "message was {msg:?}");
        assert!(!msg.contains("`&str`"), "message was {msg:?}");
    }

    #[test]
    fn test_link_rlib_aarch64_resolves_refs() {
        let rlib_path = temp_path("rlib_a64");
        fs::write(&rlib_path, build_rlib_aarch64(SPLICE_VA + 0x20)).unwrap();
        let mut bin = load(&crafted_target_aarch64());
        let applied = link_rlib(&mut bin, &rlib_path).unwrap();
        fs::remove_file(&rlib_path).ok();

        assert_eq!(applied.len(), 1);
        assert!(!applied[0].trampoline);

        let d = bin.data();
        let off = 0x1000; // SPLICE_VA

        // BL: sign-extended imm26 * 4 gives the helper's displacement.
        let bl = u32::from_le_bytes(d[off..off + 4].try_into().unwrap());
        assert_eq!(bl & 0xfc00_0000, 0x9400_0000, "BL opcode");
        let imm26 = (((bl & 0x03ff_ffff) as i32) << 6) >> 6;
        let helper_va = (SPLICE_VA as i64 + imm26 as i64 * 4) as u64;
        assert!(helper_va >= INJECT_BASE, "helper not injected");
        let hoff = bin.va_to_offset(helper_va).unwrap();
        assert_eq!(&bin.data()[hoff..hoff + A64_HELPER.len()], &A64_HELPER);

        // ADRP page + ADD lo12 reconstruct the TABLE address.
        let adrp = u32::from_le_bytes(d[off + 4..off + 8].try_into().unwrap());
        let immlo = ((adrp >> 29) & 0x3) as i64;
        let immhi = ((adrp >> 5) & 0x7ffff) as i64;
        let mut pageimm = (immhi << 2) | immlo;
        if pageimm & (1 << 20) != 0 {
            pageimm -= 1 << 21;
        }
        let page = ((SPLICE_VA + 4) & !0xfff) as i64 + pageimm * 0x1000;
        let add = u32::from_le_bytes(d[off + 8..off + 12].try_into().unwrap());
        let lo12 = ((add >> 10) & 0xfff) as i64;
        let table_va = (page + lo12) as u64;
        assert!(table_va >= INJECT_BASE, "table not injected");
        let toff = bin.va_to_offset(table_va).unwrap();
        assert_eq!(&bin.data()[toff..toff + table_data().len()], &table_data());
    }

    /// A 32-bit ARM executable shaped like [`crafted_target`]: one R+X
    /// `PT_LOAD` mapping the whole file at `TARGET_BASE` and one `PT_NOTE` for
    /// the injected segment to take over. No section headers, so nothing in it
    /// says whether the code at `SPLICE_VA` is A32 or Thumb.
    fn crafted_target_arm() -> Vec<u8> {
        let mut d = vec![0u8; FILE_LEN];
        d[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 1, 1, 1]); // ELFCLASS32, LSB
        let w16 = |d: &mut [u8], at: usize, v: u16| d[at..at + 2].copy_from_slice(&v.to_le_bytes());
        let w32 = |d: &mut [u8], at: usize, v: u32| d[at..at + 4].copy_from_slice(&v.to_le_bytes());
        w16(&mut d, 0x10, 2); // e_type = ET_EXEC
        w16(&mut d, 0x12, 40); // e_machine = EM_ARM
        w32(&mut d, 0x14, 1); // e_version
        w32(&mut d, 0x18, SPLICE_VA as u32); // e_entry
        w32(&mut d, 0x1c, 52); // e_phoff
        w16(&mut d, 0x28, 52); // e_ehsize
        w16(&mut d, 0x2a, 32); // e_phentsize
        w16(&mut d, 0x2c, 2); // e_phnum
        // (p_type, p_offset, p_vaddr, p_filesz, p_flags, p_align)
        let phdrs = [
            (1, 0, TARGET_BASE as u32, FILE_LEN as u32, 5, 0x1000), // PT_LOAD, R|X
            (4, 0x100, TARGET_BASE as u32 + 0x100, 0x20, 4, 4),     // PT_NOTE, R
        ];
        for (i, (p_type, offset, vaddr, size, flags, align)) in phdrs.into_iter().enumerate() {
            let ph = 52 + i * 32;
            let fields = [p_type, offset, vaddr, vaddr, size, size, flags, align];
            for (at, v) in fields.into_iter().enumerate() {
                w32(&mut d, ph + at * 4, v);
            }
        }
        d
    }

    /// `push {fp, lr}; bl helper; rsb r0, r0, r0, lsl #3; pop {fp, pc}`, as
    /// rustc compiles `helper(x) * 7` for `armv7-unknown-linux-gnueabihf`. ARM
    /// objects are REL, so the `bl` keeps its -8 addend in its own field.
    const A32_SPLICE: [u32; 4] = [0xe92d_4800, 0xebff_fffe, 0xe060_0180, 0xe8bd_8800];
    /// `movs r0, #42; bx lr` in Thumb.
    const T32_HELPER: [u8; 4] = [0x2a, 0x20, 0x70, 0x47];

    /// A 32-bit ARM rlib with [`A32_SPLICE`] over `[begin, begin + 0x20)` and
    /// the `helper` it calls in a section of its own. `splice` and `helper`
    /// each give the value of that function's symbol, bit 0 of which says
    /// whether it is Thumb, and the mapping symbol its section opens with,
    /// when it has one. `cpu_arch` is the `Tag_CPU_arch` build attribute the object names
    /// the CPU it was compiled for with, behind a CPU name as rustc writes it;
    /// `None` leaves the object without build attributes.
    fn build_rlib_arm(
        begin: u64,
        splice: (u64, Option<&str>),
        helper: (u64, Option<&str>),
        cpu_arch: Option<u8>,
    ) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::Arm, Endianness::Little);
        let function = |obj: &mut Object, section: &[u8], code: &[u8], name: &str, (value, mapping)| {
            let sec = obj.add_section(vec![], section.to_vec(), SectionKind::Text);
            obj.append_section_data(sec, code, 4);
            let mut symbol = |name: &str, value, kind, scope| {
                obj.add_symbol(Symbol {
                    name: name.as_bytes().to_vec(),
                    value,
                    size: 0,
                    kind,
                    scope,
                    weak: false,
                    section: WSection::Section(sec),
                    flags: SymbolFlags::None,
                })
            };
            if let Some(mapping) = mapping {
                symbol(mapping, 0, SymbolKind::Label, SymbolScope::Compilation);
            }
            (sec, symbol(name, value, SymbolKind::Text, SymbolScope::Linkage))
        };

        if let Some(cpu_arch) = cpu_arch {
            // Tag_CPU_name (5), a string; Tag_CPU_arch (6), a number.
            let attrs = [&[5][..], b"generic\0", &[6, cpu_arch]].concat();
            // A file-scope (tag 1) sub-subsection of the "aeabi" subsection,
            // each led by a length that counts itself.
            let file_scope = [&[1][..], &(attrs.len() as u32 + 5).to_le_bytes(), &attrs].concat();
            let length = (file_scope.len() as u32 + 10).to_le_bytes();
            let aeabi = [&length[..], b"aeabi\0", &file_scope];
            let sec = obj.add_section(vec![], b".ARM.attributes".to_vec(), SectionKind::Other);
            obj.section_mut(sec).flags = object::SectionFlags::Elf {
                sh_type: object::elf::SHT_ARM_ATTRIBUTES,
                sh_flags: object::elf::SectionFlags(0),
            };
            obj.append_section_data(sec, &[b"A", &aeabi.concat()[..]].concat(), 1);
        }

        let (_, helper) = function(&mut obj, b".text.helper", &T32_HELPER, "helper", helper);
        let code: Vec<u8> = A32_SPLICE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let name = format!(".rspl.{begin:x}.{:x}", begin + 0x20);
        let (rspl, _) = function(&mut obj, name.as_bytes(), &code, "compute", splice);
        obj.add_relocation(
            rspl,
            Relocation {
                offset: 4,
                symbol: helper,
                addend: 0,
                flags: RelocationFlags::Elf { r_type: object::elf::R_ARM_CALL },
            },
        )
        .unwrap();
        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// An A32 splice that calls a Thumb function is linked the way `ld` links
    /// it: the `bl` becomes a `blx`, which switches state on the way in. The
    /// helper here is the rlib's own, injected two bytes off a word boundary
    /// or on one; a Thumb function of the target's is reached the same way.
    ///
    /// The call used to be refused -- "arm branch displacement 0x131 is not
    /// 4-byte aligned" -- because bit 0 of the callee's address, which only
    /// says that it is Thumb, was taken for part of the address.
    #[test]
    fn test_link_rlib_arm_calls_a_thumb_function_with_blx() {
        let rlib = build_rlib_arm(SPLICE_VA, (0, Some("$a")), (1, Some("$t")), None);
        let (bin, applied) = run_link_on(&crafted_target_arm(), "rlib_arm_blx", &rlib);
        assert_eq!(applied.len(), 1);
        assert!(!applied[0].trampoline);

        let word = |at: usize| u32::from_le_bytes(bin.data()[at..at + 4].try_into().unwrap());
        assert_eq!(word(0x1000), A32_SPLICE[0]);
        assert_eq!(word(0x1008), A32_SPLICE[2]);
        // The rest of the range is A32 NOPs (`mov r0, r0`).
        assert_eq!(word(0x1010), 0xe1a0_0000);

        // `blx`: 1111 101H imm24, to `pc + 8 + imm24 * 4 + H * 2`.
        let blx = word(0x1004);
        assert_eq!(blx >> 25, 0x7d, "not a blx: {blx:#010x}");
        let disp = (((blx & 0x00ff_ffff) << 8) as i32 >> 6) as i64 + ((blx >> 23) & 2) as i64;
        let helper_va = (SPLICE_VA as i64 + 4 + 8 + disp) as u64;
        assert!(helper_va >= INJECT_BASE, "helper not in the injected segment");
        let hoff = bin.va_to_offset(helper_va).unwrap();
        assert_eq!(&bin.data()[hoff..hoff + T32_HELPER.len()], &T32_HELPER);

        // The same call to an A32 helper stays the `bl` it was compiled as.
        let rlib = build_rlib_arm(SPLICE_VA, (0, Some("$a")), (0, Some("$a")), None);
        let (bin, _) = run_link_on(&crafted_target_arm(), "rlib_arm_bl", &rlib);
        let bl = u32::from_le_bytes(bin.data()[0x1004..0x1008].try_into().unwrap());
        assert_eq!(bl >> 24, 0xeb, "not a bl: {bl:#010x}");
    }

    /// `blx <label>` arrived with ARMv5T. A crate compiled for ARMv4T (an
    /// ARM7TDMI) gets no `blx` written into it, which that CPU would take as
    /// an undefined instruction: the call is refused, naming the way round.
    /// From ARMv5T on, and for an object that does not say, it is linked.
    #[test]
    fn test_link_rlib_arm_writes_no_blx_for_armv4t() {
        let rlib = |cpu_arch| build_rlib_arm(SPLICE_VA, (0, Some("$a")), (1, Some("$t")), cpu_arch);
        // 2 is ARMv4T, 3 ARMv5T, 10 ARMv7.
        let msg = link_err_on(&crafted_target_arm(), "rlib_arm_v4t", &rlib(Some(2)));
        assert!(msg.contains("relocation against \"helper\""), "{msg}");
        assert!(msg.contains("ARMv4T") && msg.contains("through a pointer"), "{msg}");
        for cpu_arch in [3, 10] {
            let rlib = rlib(Some(cpu_arch));
            let (bin, _) = run_link_on(&crafted_target_arm(), "rlib_arm_v5t", &rlib);
            assert_eq!(bin.data()[0x1007] >> 1, 0x7d, "ARM arch {cpu_arch}: not a blx");
        }
        // An A32 callee needs no `blx`, whatever the CPU.
        let rlib = build_rlib_arm(SPLICE_VA, (0, Some("$a")), (0, Some("$a")), Some(2));
        let (bin, _) = run_link_on(&crafted_target_arm(), "rlib_arm_v4t_bl", &rlib);
        assert_eq!(bin.data()[0x1007], 0xeb);
    }

    /// A splice compiled as Thumb is refused, whichever of its two marks says
    /// so: the item's own symbol with bit 0 set, or a `$t` mapping symbol.
    ///
    /// Everything resplice writes on 32-bit ARM is A32, and the target calls
    /// the range in the state of the function it held. A Thumb leaf that fit
    /// its range was written over an A32 function and reported as applied;
    /// the patched program ran its bytes as A32 instructions and returned the
    /// wrong value.
    #[test]
    fn test_link_rlib_arm_refuses_a_thumb_splice() {
        for (tag, splice) in [
            ("rlib_arm_thumb_sym", (1, None)),
            ("rlib_arm_thumb_map", (0, Some("$t"))),
            ("rlib_arm_thumb_map_suffix", (0, Some("$t.3"))),
        ] {
            let rlib = build_rlib_arm(SPLICE_VA, splice, (0, Some("$a")), None);
            let msg = link_err_on(&crafted_target_arm(), tag, &rlib);
            assert!(msg.contains("compiled as Thumb (T32) code"), "{tag}: {msg}");
            assert!(
                msg.contains(&format!("splice {SPLICE_VA:#x}..{:#x}", SPLICE_VA + 0x20)),
                "{tag}: {msg}"
            );
            assert!(msg.contains("`arm*` triple"), "{tag}: {msg}");
        }

        // An A32 splice over a range 2 bytes off a word boundary is over a
        // Thumb function, which is all a target with no symbol table can be
        // told about it.
        let rlib = build_rlib_arm(SPLICE_VA + 2, (0, Some("$a")), (0, Some("$a")), None);
        let msg = link_err_on(&crafted_target_arm(), "rlib_arm_thumb_range", &rlib);
        assert!(msg.contains("instruction boundary"), "{msg}");
        assert!(msg.contains("is Thumb (T32) code"), "{msg}");
    }

    /// Every aarch64 instruction is a 4-byte word on a 4-byte boundary. A code
    /// splice whose `begin` is off one was written there anyway and reported as
    /// applied, and the patched program died with SIGILL on its first call; one
    /// whose `end` is off one has its NOP fill write half an instruction over
    /// the head of the next. Both must be refused before anything is written.
    #[test]
    fn test_link_rlib_aarch64_rejects_misaligned_code_splice() {
        for (begin, end) in [
            (SPLICE_VA + 2, SPLICE_VA + 0x22),
            (SPLICE_VA, SPLICE_VA + 0x1e),
        ] {
            let rlib_path = temp_path("rlib_a64_misaligned");
            fs::write(&rlib_path, build_rlib_aarch64_at(begin, end)).unwrap();
            let original = crafted_target_aarch64();
            let mut bin = load(&original);
            let err = link_rlib(&mut bin, &rlib_path).unwrap_err();
            fs::remove_file(&rlib_path).ok();

            let msg = format!("{err:#}");
            assert!(msg.contains("instruction boundary"), "message was {msg:?}");
            assert!(msg.contains(&format!("{begin:#x}..{end:#x}")), "message was {msg:?}");
            assert_eq!(bin.data(), &original[..], "{begin:#x}..{end:#x}: target was modified");
        }
    }

    /// A splice whose range the target does not map at all is reported as
    /// exactly that, however far away it is.
    ///
    /// The usual way to get there is a run-time address copied out of a
    /// debugger, `0xaaaaaaaa0900` for what the image calls `0x900`. The range
    /// was only translated once the relocations had been resolved, and a range
    /// that far from the injected segment never got that far: the splice's
    /// `bl` to its helper (or, for an oversized one, the trampoline) was refused
    /// as out of reach, with advice to pick an `--inject-base` closer to it --
    /// which no base can follow, since the range is not in the target.
    #[test]
    fn test_link_rlib_aarch64_reports_unmapped_range_before_reach() {
        const FAR: u64 = 0xaaaa_aaaa_0000;
        // `A64_SPLICE` is 16 bytes: fits the first range, is trampolined from
        // the second.
        for (begin, end) in [(FAR, FAR + 0x20), (FAR, FAR + 8)] {
            let rlib_path = temp_path("rlib_a64_unmapped");
            fs::write(&rlib_path, build_rlib_aarch64_at(begin, end)).unwrap();
            let original = crafted_target_aarch64();
            let mut bin = load(&original);
            let err = link_rlib(&mut bin, &rlib_path).unwrap_err();
            fs::remove_file(&rlib_path).ok();

            let msg = format!("{err:#}");
            assert!(
                msg.contains(&format!("splice {begin:#x}..{end:#x}")),
                "message was {msg:?}"
            );
            assert!(msg.contains("not mapped by any PT_LOAD"), "message was {msg:?}");
            assert!(!msg.contains("inject-base"), "message was {msg:?}");
            assert_eq!(bin.data(), &original[..], "{begin:#x}..{end:#x}: target was modified");
        }
    }

    #[test]
    fn test_link_rlib_arch_mismatch_errors() {
        // An aarch64 rlib spliced into an x86-64 target must be rejected.
        let rlib_path = temp_path("rlib_mismatch");
        fs::write(&rlib_path, build_rlib_aarch64(SPLICE_VA + 0x20)).unwrap();
        let mut bin = load(&crafted_target()); // x86-64
        let err = link_rlib(&mut bin, &rlib_path).unwrap_err();
        fs::remove_file(&rlib_path).ok();

        let msg = err.to_string();
        assert!(msg.contains("aarch64"), "message was {msg:?}");
        assert!(msg.contains("x86-64"), "message was {msg:?}");
    }

    /// The target passed where the rlib goes is refused by name and with the
    /// argument order, not as an "unsupported archive identifier"; anything
    /// else that is not an archive at least names the file.
    #[test]
    fn test_link_rlib_names_an_elf_or_non_archive_rlib_path() {
        let target = crafted_target();
        let mut bin = load(&target);

        let elf_path = temp_path("rlib_is_elf");
        fs::write(&elf_path, &target).unwrap();
        let err = link_rlib(&mut bin, &elf_path).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains(&format!("{elf_path:?}")), "message was {msg:?}");
        assert!(msg.contains("is an ELF file"), "message was {msg:?}");
        assert!(msg.contains("<ORIGINAL_BINARY> <RLIB> <OUTPUT_BINARY>"), "message was {msg:?}");
        fs::remove_file(&elf_path).ok();

        let junk_path = temp_path("rlib_is_junk");
        fs::write(&junk_path, b"not an archive at all").unwrap();
        let err = link_rlib(&mut bin, &junk_path).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains(&format!("{junk_path:?}")), "message was {msg:?}");
        fs::remove_file(&junk_path).ok();

        assert_eq!(bin.data(), &target[..], "target was modified");
    }

    const STR_DATA: [u8; 4] = *b"abc\0";
    /// An 8-byte splice: `lea rax, [rip + NAMES]` (operand@3); `ret`.
    const PTR_SPLICE_CODE: [u8; 8] = [0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3];

    /// An rlib whose splice reads a `static` that itself holds a pointer. rustc
    /// emits such a `static` into a `SHF_WRITE` `.data.rel.ro` section (named
    /// `data_section` here so the same builder can produce genuinely mutable
    /// data), with a relocation at `ptr_reloc_off` for the pointer it contains
    /// (an offset past the end of the 8-byte static makes it malformed).
    fn build_rlib_relro(data_section: &str, ptr_reloc_off: u64) -> Vec<u8> {
        build_rlib_relro_data(data_section, ptr_reloc_off, &[0u8; 8], false)
    }

    /// [`build_rlib_relro`], with `data` as the contents of the section holding
    /// the pointer, and the pointer aimed at a function (a one-byte `ret` in a
    /// `.text` section of its own) rather than a string when `to_code` is set.
    fn build_rlib_relro_data(
        data_section: &str,
        ptr_reloc_off: u64,
        data: &[u8],
        to_code: bool,
    ) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);

        let str_sym = if to_code {
            let text = obj.add_section(vec![], b".text._ZN4play5apply".to_vec(), SectionKind::Text);
            obj.append_section_data(text, &[0xc3], 16);
            obj.section_symbol(text)
        } else {
            let strs =
                obj.add_section(vec![], b".rodata.str1.1".to_vec(), SectionKind::ReadOnlyData);
            obj.append_section_data(strs, &STR_DATA, 1);
            obj.section_symbol(strs)
        };

        // `static NAMES: &[u8; 4] = &STR;` — one pointer, relocated at link time.
        let names_sec =
            obj.add_section(vec![], data_section.as_bytes().to_vec(), SectionKind::Data);
        obj.append_section_data(names_sec, data, 8);
        let names_sym = obj.add_symbol(Symbol {
            name: b"NAMES".to_vec(),
            value: 0,
            size: data.len() as u64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: WSection::Section(names_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            names_sec,
            Relocation {
                offset: ptr_reloc_off,
                symbol: str_sym,
                addend: 0,
                flags: RelocationFlags::Elf { r_type: object::elf::R_X86_64_64 },
            },
        )
        .unwrap();

        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, &PTR_SPLICE_CODE, 16);
        obj.add_relocation(
            rspl,
            Relocation {
                offset: 3,
                symbol: names_sym,
                addend: -4,
                flags: RelocationFlags::Elf { r_type: object::elf::R_X86_64_PC32 },
            },
        )
        .unwrap();

        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// RELRO data is only writable while a dynamic linker relocates it, and
    /// `resplice` does that statically — so it must be injected like `.rodata`,
    /// not rejected as mutable. Rejecting it would fail on an ordinary immutable
    /// `static` that happens to contain a reference.
    #[test]
    fn test_link_rlib_injects_relro_data() {
        let (bin, applied) = run_link(&build_rlib_relro(".data.rel.ro.NAMES", 0));
        assert_eq!(applied.len(), 1);
        assert!(!applied[0].trampoline);

        // Follow `lea rax, [rip + NAMES]` to the injected `static`.
        let d = bin.data();
        assert_eq!(d[0x1000 + 2], 0x05, "lea opcode");
        let disp = i32::from_le_bytes(d[0x1003..0x1007].try_into().unwrap());
        let names_va = (SPLICE_VA as i64 + 7 + disp as i64) as u64;
        assert!(names_va >= INJECT_BASE, "RELRO data not in injected segment");

        // The pointer it holds must have been relocated to the injected string.
        let noff = bin.va_to_offset(names_va).unwrap();
        let str_va = u64::from_le_bytes(d[noff..noff + 8].try_into().unwrap());
        assert!(str_va >= INJECT_BASE, "pointer {str_va:#x} not relocated");
        let soff = bin.va_to_offset(str_va).unwrap();
        assert_eq!(&d[soff..soff + STR_DATA.len()], &STR_DATA);
    }

    /// Data that really is mutable at runtime still has to be refused: the
    /// injected segment is mapped read-only.
    #[test]
    fn test_link_rlib_rejects_mutable_data() {
        let rlib_path = temp_path("rlib_mutable");
        fs::write(&rlib_path, build_rlib_relro(".data.COUNTER", 0)).unwrap();
        let mut bin = load(&crafted_target());
        let err = link_rlib(&mut bin, &rlib_path).unwrap_err();
        fs::remove_file(&rlib_path).ok();

        let msg = err.to_string();
        assert!(msg.contains("writable section"), "message was {msg:?}");
        assert!(msg.contains(".data.COUNTER"), "message was {msg:?}");
    }

    /// A splice that reaches a thread-local (`thread_local!`) is refused by
    /// name, not by the number of the TLS relocation that reaches it: the
    /// section is a TLS template, which is neither writable data nor anything
    /// the injected segment can hold, and the relocation type alone (here
    /// `R_X86_64_TLSGD`) said nothing about what the user wrote.
    #[test]
    fn test_link_rlib_rejects_thread_local() {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        for (name, kind) in [
            (".tbss.COUNTER", SectionKind::UninitializedTls),
            (".tdata.COUNTER", SectionKind::Tls),
        ] {
            let mut obj =
                Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
            let tls = obj.add_section(vec![], name.as_bytes().to_vec(), kind);
            if kind == SectionKind::Tls {
                obj.append_section_data(tls, &[7, 0, 0, 0], 4);
            } else {
                obj.append_section_bss(tls, 4, 4);
            }
            let counter = obj.add_symbol(Symbol {
                name: b"COUNTER".to_vec(),
                value: 0,
                size: 4,
                kind: SymbolKind::Tls,
                scope: SymbolScope::Compilation,
                weak: false,
                section: WSection::Section(tls),
                flags: SymbolFlags::None,
            });
            let rspl_name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
            let rspl = obj.add_section(vec![], rspl_name, SectionKind::Text);
            // `lea rdi, [rip + COUNTER@tlsgd]` (operand@3); `ret`.
            obj.append_section_data(rspl, &[0x48, 0x8d, 0x3d, 0, 0, 0, 0, 0xc3], 16);
            obj.add_relocation(
                rspl,
                Relocation {
                    offset: 3,
                    symbol: counter,
                    addend: -4,
                    flags: RelocationFlags::Elf { r_type: object::elf::R_X86_64_TLSGD },
                },
            )
            .unwrap();

            let rlib_path = temp_path("rlib_tls");
            fs::write(&rlib_path, ar_wrap("splice.o", &obj.write().unwrap())).unwrap();
            let mut bin = load(&crafted_target());
            let err = link_rlib(&mut bin, &rlib_path).unwrap_err();
            fs::remove_file(&rlib_path).ok();

            let msg = err.to_string();
            assert!(msg.contains("thread-local section"), "message was {msg:?}");
            assert!(msg.contains(name), "message was {msg:?}");
        }
    }

    /// An 8-byte splice: `mov rax, [rip + d32]` (operand@3); `ret`.
    const GOT_SPLICE_CODE: [u8; 8] = [0x48, 0x8b, 0x05, 0, 0, 0, 0, 0xc3];

    /// An rlib whose splice reaches its `TABLE` indirectly, through a
    /// `GOTPCREL`-style reference. There is no GOT in the injected segment to
    /// point it at, so the linker has to synthesize a slot holding `TABLE`'s
    /// address and aim the load at that.
    fn build_rlib_got() -> Vec<u8> {
        build_rlib_got_typed(object::elf::R_X86_64_REX_GOTPCRELX)
    }

    /// [`build_rlib_got`] with the GOT-style relocation of type `r_type`.
    fn build_rlib_got_typed(r_type: object::elf::RelocationType) -> Vec<u8> {
        build_rlib_table_refs(&GOT_SPLICE_CODE, &[(3, r_type)])
    }

    /// An rlib whose splice is `code`, with a relocation against its `TABLE`
    /// for each `(offset, type)` of `relocs`, every one a 32-bit field at the
    /// end of its instruction.
    fn build_rlib_table_refs(code: &[u8], relocs: &[(u64, RelocationType)]) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);

        let table = table_data();
        let rodata = obj.add_section(vec![], b".rodata.table".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(rodata, &table, 8);
        let table_sym = obj.add_symbol(Symbol {
            name: b"TABLE".to_vec(),
            value: 0,
            size: table.len() as u64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: WSection::Section(rodata),
            flags: SymbolFlags::None,
        });

        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, code, 16);
        for &(offset, r_type) in relocs {
            obj.add_relocation(
                rspl,
                Relocation {
                    offset,
                    symbol: table_sym,
                    addend: -4,
                    flags: RelocationFlags::Elf { r_type },
                },
            )
            .unwrap();
        }

        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// A GOT-style reference is satisfied by a slot the linker synthesizes in
    /// the injected segment: the load must reach that slot, and the slot must
    /// hold the address of the injected data.
    #[test]
    fn test_link_rlib_synthesizes_a_got_slot() {
        let (bin, applied) = run_link_on(&crafted_target(), "rlib_got", &build_rlib_got());
        assert_eq!(applied.len(), 1);

        // Follow `mov rax, [rip + d32]` to the slot, and the slot to the table.
        let d = bin.data();
        let disp = i32::from_le_bytes(d[0x1003..0x1007].try_into().unwrap());
        let slot_va = (SPLICE_VA as i64 + 7 + disp as i64) as u64;
        assert!(slot_va >= INJECT_BASE, "GOT slot {slot_va:#x} not injected");
        let soff = bin.va_to_offset(slot_va).unwrap();
        let table_va = u64::from_le_bytes(d[soff..soff + 8].try_into().unwrap());
        assert!(table_va >= INJECT_BASE, "slot holds {table_va:#x}, not injected data");
        let toff = bin.va_to_offset(table_va).unwrap();
        assert_eq!(&d[toff..toff + table_data().len()], &table_data());
    }

    /// Every value `resplice` resolves is a link-time one, and a
    /// position-independent target -- a PIE, which is what `cc` produces by
    /// default, or a shared library -- is mapped at a base the loader picks. A
    /// displacement survives that; an absolute address does not, and nothing
    /// relocates it afterwards, because `resplice` emits no dynamic
    /// relocations.
    ///
    /// Both ways of writing one have to be refused. The target used to be
    /// patched regardless, and reported as a successful splice: a `static`
    /// holding a reference (an ordinary `[&[u8; 4]; 2]`) was injected with the
    /// pointer it contains left as a link-time offset, so the patched binary
    /// dereferenced the bottom of its address space and died on the first read.
    #[test]
    fn test_link_rlib_rejects_absolute_references_into_a_pie_target() {
        const ANON_SECTION: &str = ".data.rel.ro..Lanon.0123456789abcdef.1";
        // `Location { file: "abc", line: 12, col: 9 }`, the pointer left zero
        // for the relocation to fill.
        const LOCATION: [u8; 24] = {
            let mut l = [0u8; 24];
            l[8] = 3;
            l[16] = 12;
            l[20] = 9;
            l
        };
        // A vtable: null `drop_in_place`, size 4, align 4, then one method
        // pointer left zero for the relocation to fill.
        const VTABLE: [u8; 32] = {
            let mut v = [0u8; 32];
            v[8] = 4;
            v[16] = 4;
            v
        };
        for (tag, rlib, cue) in [
            // `R_X86_64_64`: the pointer inside an injected RELRO `static`.
            (
                "rlib_pie_abs",
                build_rlib_relro(".data.rel.ro.NAMES", 0),
                ".data.rel.ro.NAMES",
            ),
            // The same pointer in a lookup table LLVM built out of a `match`:
            // no `static` in the crate holds it, so the refusal names the
            // flag that stops LLVM building the table instead.
            (
                "rlib_pie_switch",
                build_rlib_relro(".data.rel.ro..Lswitch.table._ZN4play6lookup17h0123E", 0),
                "-C jump-tables=no",
            ),
            // The `core::panic::Location` behind a bounds check: a pointer to
            // the file name (`abc`, 3 bytes), its length, the line and the
            // column. The refusal names the panic it records, which is the
            // line of the crate to change.
            (
                "rlib_pie_location",
                build_rlib_relro_data(ANON_SECTION, 0, &LOCATION, false),
                "panic at abc:12:9",
            ),
            // The vtable of a `&dyn Trait`: no drop glue, size and alignment
            // 4, then the one method. The refusal names `dyn Trait` and the
            // generic parameter that calls the method directly.
            (
                "rlib_pie_vtable",
                build_rlib_relro_data(ANON_SECTION, 0x18, &VTABLE, true),
                "`impl Trait`",
            ),
            // A table of function pointers the crate wrote has a pointer where
            // a vtable keeps its size, and is not taken for one.
            (
                "rlib_pie_fn_table",
                build_rlib_relro_data(ANON_SECTION, 0x8, &[0u8; 32], true),
                "`&str`",
            ),
            // Nor is a vtable-shaped constant pointing at data.
            (
                "rlib_pie_vtable_to_data",
                build_rlib_relro_data(ANON_SECTION, 0x18, &VTABLE, false),
                "`&str`",
            ),
            // An anonymous constant without any of those shapes is not taken
            // for one.
            ("rlib_pie_anon", build_rlib_relro(ANON_SECTION, 0), "`&str`"),
            // A synthesized GOT slot, which holds an address just the same,
            // when the instruction under it is not one `arch::relax_got` can
            // turn PC-relative: plain `GOTPCREL` promises nothing about it.
            (
                "rlib_pie_got",
                build_rlib_got_typed(object::elf::R_X86_64_GOTPCREL),
                "GOT slot",
            ),
        ] {
            let rlib_path = temp_path(tag);
            fs::write(&rlib_path, &rlib).unwrap();
            let mut bin = load(&crafted_pie_target());
            let result = link_rlib(&mut bin, &rlib_path);
            fs::remove_file(&rlib_path).ok();

            let msg = format!("{:#}", result.expect_err("expected an error"));
            assert!(msg.contains("position-independent"), "message was {msg:?}");
            assert!(msg.contains(cue), "message was {msg:?}");
            // Only a compiler-built table is blamed on the compiler.
            assert_eq!(
                msg.contains("jump-tables"),
                tag == "rlib_pie_switch",
                "message was {msg:?}"
            );
            // Only a record of a panic's location is blamed on a panic.
            assert_eq!(
                msg.contains("core::panic::Location"),
                tag == "rlib_pie_location",
                "message was {msg:?}"
            );
            // A debug build records one for its call to `get_unchecked`,
            // which is `#[track_caller]`, so the source-level advice alone
            // sends the user back to what they wrote: only `--release`
            // drops it.
            if tag == "rlib_pie_location" {
                assert!(msg.contains("build with `--release`"), "message was {msg:?}");
            }
            // Only a vtable is blamed on `dyn Trait`.
            assert_eq!(
                msg.contains("dyn Trait"),
                tag == "rlib_pie_vtable",
                "message was {msg:?}"
            );
            // Refused before anything was written over the target's own bytes.
            assert_eq!(&bin.data()[0x1000..0x1020], &[0xcc; 0x20], "target was patched");

            // The same rlib still links against the same target as `ET_EXEC`:
            // the absolute reference is the only thing being refused.
            let (_, applied) = run_link_on(&crafted_target(), tag, &rlib);
            assert_eq!(applied.len(), 1);
        }
    }

    /// The counterpart: a position-independent target is not refused wholesale.
    /// A call and a PC-relative data reference -- what the bulk of a replacement
    /// compiles into -- are shifted along with everything they point at, so they
    /// are as correct in a PIE as in a fixed-address executable and must still
    /// be linked.
    #[test]
    fn test_link_rlib_accepts_pc_relative_references_into_a_pie_target() {
        let (bin, applied) =
            run_link_on(&crafted_pie_target(), "rlib_pie_pcrel", &build_rlib(SPLICE_VA + 0x20));
        assert_eq!(applied.len(), 1);
        assert!(!applied[0].trampoline);
        assert_refs_resolved(&bin, 0x1000, SPLICE_VA);
    }

    /// A relaxable GOT reference into a position-independent target is turned
    /// PC-relative instead of refused. rustc reaches every `extern` static --
    /// which is how a splice names a global of the target -- through the GOT,
    /// so refusing these left a PIE's globals out of reach altogether.
    ///
    /// `mov rax, [rip + TABLE@GOTPCREL]` must come out as
    /// `lea rax, [rip + TABLE]`, its displacement aimed at the table itself.
    #[test]
    fn test_link_rlib_relaxes_a_got_load_in_a_pie_target() {
        let (bin, applied) =
            run_link_on(&crafted_pie_target(), "rlib_pie_relax", &build_rlib_got());
        assert_eq!(applied.len(), 1);

        let d = bin.data();
        assert_eq!(
            &d[0x1000..0x1003],
            &[0x48, 0x8d, 0x05],
            "mov was not relaxed to lea"
        );
        let disp = i32::from_le_bytes(d[0x1003..0x1007].try_into().unwrap());
        let table_va = (SPLICE_VA as i64 + 7 + disp as i64) as u64;
        assert!(
            table_va >= INJECT_BASE,
            "lea points at {table_va:#x}, not injected data"
        );
        let toff = bin.va_to_offset(table_va).unwrap();
        assert_eq!(&d[toff..toff + table_data().len()], &table_data());
    }

    /// Where the tests below put a two-pointer table in the crafted target.
    const TABLE_VA: u64 = TARGET_BASE + 0x1800;
    /// File offsets [`with_dynamic`] puts its `DT_RELA` and `DT_RELR` tables at.
    const RELA_OFF: usize = 0x300;

    /// `target` with a `PT_DYNAMIC` naming the relocations the loader applies
    /// at startup: `rela` as `(r_offset, r_type, r_addend)` entries of the
    /// table `rela_tag` names (`DT_RELA`, or `DT_JMPREL` for the PLT's), and
    /// `relr` as the words of a `DT_RELR` table. All of it sits in the first
    /// page, which the one `PT_LOAD` maps.
    fn with_dynamic(
        mut d: Vec<u8>,
        rela_tag: u64,
        rela: &[(u64, u32, u64)],
        relr: &[u64],
    ) -> Vec<u8> {
        use goblin::elf::dynamic::{DT_JMPREL, DT_PLTRELSZ, DT_RELA, DT_RELASZ};
        const DYNAMIC_OFF: usize = 0x200;
        const RELR_OFF: usize = 0x500;
        let w64 = |d: &mut [u8], at: usize, v: u64| d[at..at + 8].copy_from_slice(&v.to_le_bytes());

        for (i, &(r_offset, r_type, r_addend)) in rela.iter().enumerate() {
            let at = RELA_OFF + i * 24;
            w64(&mut d, at, r_offset);
            w64(&mut d, at + 8, r_type as u64);
            w64(&mut d, at + 16, r_addend);
        }
        for (i, &word) in relr.iter().enumerate() {
            w64(&mut d, RELR_OFF + i * 8, word);
        }
        let size_tag = match rela_tag {
            DT_RELA => DT_RELASZ,
            DT_JMPREL => DT_PLTRELSZ,
            other => panic!("no size tag for dynamic tag {other}"),
        };
        let tags = [
            (rela_tag, TARGET_BASE + RELA_OFF as u64),
            (size_tag, rela.len() as u64 * 24),
            (36, TARGET_BASE + RELR_OFF as u64), // DT_RELR
            (35, relr.len() as u64 * 8),         // DT_RELRSZ
            (0, 0),                              // DT_NULL
        ];
        for (i, (tag, value)) in tags.into_iter().enumerate() {
            w64(&mut d, DYNAMIC_OFF + i * 16, tag);
            w64(&mut d, DYNAMIC_OFF + i * 16 + 8, value);
        }

        // A third program header, after the PT_LOAD and the PT_NOTE.
        let ph = 64 + 2 * 56;
        d[ph..ph + 4].copy_from_slice(&2u32.to_le_bytes()); // PT_DYNAMIC
        d[ph + 4..ph + 8].copy_from_slice(&4u32.to_le_bytes()); // R
        w64(&mut d, ph + 8, DYNAMIC_OFF as u64);
        w64(&mut d, ph + 16, TARGET_BASE + DYNAMIC_OFF as u64);
        w64(&mut d, ph + 24, TARGET_BASE + DYNAMIC_OFF as u64);
        w64(&mut d, ph + 32, tags.len() as u64 * 16);
        w64(&mut d, ph + 40, tags.len() as u64 * 16);
        w64(&mut d, ph + 48, 8);
        d[0x38..0x3a].copy_from_slice(&3u16.to_le_bytes()); // e_phnum
        d
    }

    /// An rlib whose `static` splice replaces the two-word table at
    /// [`TABLE_VA`]: a pointer to a function of its own, then either a pointer
    /// two bytes into a string of its own or, with `second_pointer` unset, the
    /// plain bytes [`PLAIN_WORD`]. `symbol` instead aims the first pointer at
    /// an absolute symbol of that value -- a constant, not an address.
    fn build_rlib_pointer_table(
        aarch64: bool,
        second_pointer: bool,
        symbol: Option<u64>,
    ) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let (arch, r_type, ret): (_, _, &[u8]) = if aarch64 {
            (Architecture::Aarch64, object::elf::R_AARCH64_ABS64, &[0xc0, 0x03, 0x5f, 0xd6])
        } else {
            (Architecture::X86_64, object::elf::R_X86_64_64, &[0xc3])
        };
        let mut obj = Object::new(BinaryFormat::Elf, arch, Endianness::Little);

        let text = obj.add_section(vec![], b".text.handler".to_vec(), SectionKind::Text);
        obj.append_section_data(text, ret, 4);
        let handler = match symbol {
            None => obj.section_symbol(text),
            Some(value) => obj.add_symbol(Symbol {
                name: b"LIMIT".to_vec(),
                value,
                size: 0,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: WSection::Absolute,
                flags: SymbolFlags::None,
            }),
        };
        let strs = obj.add_section(vec![], b".rodata.str1.1".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(strs, &STR_DATA, 1);
        let string = obj.section_symbol(strs);

        let name = format!(".rspl.{TABLE_VA:x}.{:x}", TABLE_VA + 16).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::ReadOnlyData);
        let mut table = [0u8; 16];
        if !second_pointer {
            table[8..].copy_from_slice(&PLAIN_WORD.to_le_bytes());
        }
        obj.append_section_data(rspl, &table, 8);
        for (offset, symbol, addend) in [(0, handler, 0), (8, string, 2)] {
            if offset == 8 && !second_pointer {
                continue;
            }
            obj.add_relocation(
                rspl,
                Relocation {
                    offset,
                    symbol,
                    addend,
                    flags: RelocationFlags::Elf { r_type },
                },
            )
            .unwrap();
        }
        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// What [`build_rlib_pointer_table`] stores in a word that is not a pointer.
    const PLAIN_WORD: u64 = 0x1122_3344_5566_7788;

    /// `R_X86_64_RELATIVE`/`R_AARCH64_RELATIVE` and the `GLOB_DAT` of each, for
    /// the crafted target of that architecture.
    fn dyn_types(aarch64: bool) -> (u32, u32) {
        if aarch64 {
            (object::elf::R_AARCH64_RELATIVE.0, object::elf::R_AARCH64_GLOB_DAT.0)
        } else {
            (object::elf::R_X86_64_RELATIVE.0, object::elf::R_X86_64_GLOB_DAT.0)
        }
    }

    /// [`crafted_target`] for either architecture, position-independent.
    fn crafted_pie(aarch64: bool) -> Vec<u8> {
        let mut d = if aarch64 { crafted_target_aarch64() } else { crafted_target() };
        d[0x10..0x12].copy_from_slice(&goblin::elf::header::ET_DYN.to_le_bytes());
        d
    }

    /// A position-independent target stores a pointer as a word plus an
    /// `R_*_RELATIVE` dynamic relocation, and the loader computes the word from
    /// the relocation's addend alone. A `static` splice that stores pointers of
    /// its own in those words was refused outright, as an absolute address
    /// nothing would relocate -- so a table of strings or handlers in a PIE
    /// could not be replaced at all. The relocations are already there: aiming
    /// their addends at the new addresses is all it takes.
    #[test]
    fn test_link_rlib_retargets_the_targets_relative_relocations() {
        use goblin::elf::dynamic::DT_RELA;
        let word = |d: &[u8], at: usize| u64::from_le_bytes(d[at..at + 8].try_into().unwrap());

        for aarch64 in [false, true] {
            let (relative, _) = dyn_types(aarch64);
            let target = with_dynamic(
                crafted_pie(aarch64),
                DT_RELA,
                &[
                    (TABLE_VA, relative, 0x1111),
                    (TABLE_VA + 8, relative, 0x2222),
                    // The word after the table: not the splice's to touch.
                    (TABLE_VA + 16, relative, 0x3333),
                ],
                &[],
            );
            let rlib = build_rlib_pointer_table(aarch64, true, None);
            let (bin, applied) = run_link_on(&target, "rlib_retarget", &rlib);
            assert_eq!(applied.len(), 1);

            let d = bin.data();
            let (handler, string) = (word(d, RELA_OFF + 16), word(d, RELA_OFF + 24 + 16));
            assert!(handler >= INJECT_BASE, "addend {handler:#x} is not the injected fn");
            let ret: &[u8] = if aarch64 { &[0xc0, 0x03, 0x5f, 0xd6] } else { &[0xc3] };
            let off = bin.va_to_offset(handler).unwrap();
            assert_eq!(&d[off..off + ret.len()], ret);
            // `S + A`: two bytes into the injected string.
            let off = bin.va_to_offset(string).unwrap();
            assert_eq!(&d[off..off + 2], &STR_DATA[2..]);
            // The words hold the same link-time addresses, as a linker leaves
            // them, and the relocations are otherwise as they were.
            assert_eq!([word(d, 0x1800), word(d, 0x1808)], [handler, string]);
            for i in 0..3 {
                assert_eq!(word(d, RELA_OFF + i * 24), TABLE_VA + i as u64 * 8);
                assert_eq!(word(d, RELA_OFF + i * 24 + 8), relative as u64);
            }
            assert_eq!(word(d, RELA_OFF + 2 * 24 + 16), 0x3333, "neighbour retargeted");
        }
    }

    /// `-z pack-relative-relocs` keeps no addend: a `DT_RELR` entry has the
    /// loader add the load base to what the word already holds, so the
    /// link-time address the splice writes there is the whole of the job.
    #[test]
    fn test_link_rlib_stores_pointers_in_relr_words() {
        use goblin::elf::dynamic::DT_RELA;
        let word = |d: &[u8], at: usize| u64::from_le_bytes(d[at..at + 8].try_into().unwrap());
        // The word at `TABLE_VA`, then a bitmap naming the one after it.
        let target = with_dynamic(crafted_pie_target(), DT_RELA, &[], &[TABLE_VA, 0b11]);

        let rlib = build_rlib_pointer_table(false, true, None);
        let (bin, applied) = run_link_on(&target, "rlib_relr", &rlib);
        assert_eq!(applied.len(), 1);
        let d = bin.data();
        assert!(word(d, 0x1800) >= INJECT_BASE && word(d, 0x1808) >= INJECT_BASE);

        // Plain bytes in the second word would have the load base added.
        let plain = build_rlib_pointer_table(false, false, None);
        let msg = link_err_on(&target, "rlib_relr_plain", &plain);
        assert!(msg.contains("0x401808..0x401810"), "message was {msg:?}");
        assert!(msg.contains("adds the load base"), "message was {msg:?}");
    }

    /// The other side of it. Whatever a splice writes over a word the loader
    /// relocates is gone before `main`, so a `static` of integers spliced over
    /// a PIE's table of pointers was reported as applied and changed nothing --
    /// or changed only the fields in between, leaving a table half the
    /// target's and half the splice's.
    #[test]
    fn test_link_rlib_refuses_bytes_the_loader_overwrites() {
        use goblin::elf::dynamic::{DT_JMPREL, DT_RELA};

        for aarch64 in [false, true] {
            let (relative, glob_dat) = dyn_types(aarch64);
            let both = [(TABLE_VA, relative, 0x1111), (TABLE_VA + 8, relative, 0x2222)];
            let pie = || crafted_pie(aarch64);

            // Plain bytes over a relative relocation.
            let target = with_dynamic(pie(), DT_RELA, &both, &[]);
            let plain = build_rlib_pointer_table(aarch64, false, None);
            let msg = link_err_on(&target, "rlib_loader_plain", &plain);
            assert!(msg.contains("data splice 0x401800..0x401810"), "message was {msg:?}");
            assert!(msg.contains("0x401808..0x401810"), "message was {msg:?}");
            assert!(msg.contains("dynamic loader overwrites"), "message was {msg:?}");
            assert!(msg.contains("store a pointer there"), "message was {msg:?}");
            assert!(msg.contains("ending the splice at 0x401808"), "message was {msg:?}");

            // An absolute symbol is a constant: adding the load base to it
            // would make it something else.
            let constant = build_rlib_pointer_table(aarch64, true, Some(0x40));
            let msg = link_err_on(&target, "rlib_loader_const", &constant);
            assert!(msg.contains("0x401800..0x401808"), "message was {msg:?}");
            assert!(msg.contains("beginning the splice at 0x401808"), "message was {msg:?}");

            // A pointer over a word bound to a symbol at load time: there is
            // no addend to aim, and the loader's lookup wins. Not blamed on
            // the absence of a relocation, which is not what is wrong here.
            let bound = [(TABLE_VA, relative, 0x1111), (TABLE_VA + 8, glob_dat, 0)];
            let target = with_dynamic(pie(), DT_RELA, &bound, &[]);
            let pointers = build_rlib_pointer_table(aarch64, true, None);
            let msg = link_err_on(&target, "rlib_loader_symbol", &pointers);
            assert!(msg.contains("0x401808..0x401810"), "message was {msg:?}");
            assert!(msg.contains("address of a symbol"), "message was {msg:?}");
            assert!(!msg.contains("store a pointer there"), "message was {msg:?}");
            assert!(!msg.contains("adds no dynamic relocations"), "message was {msg:?}");

            // A relocated word under a code splice (a text relocation).
            let text = [(SPLICE_VA + 8, relative, 0x1111)];
            let target = with_dynamic(pie(), DT_RELA, &text, &[]);
            let code = if aarch64 {
                build_rlib_aarch64(SPLICE_VA + 0x20)
            } else {
                build_rlib(SPLICE_VA + 0x20)
            };
            let msg = link_err_on(&target, "rlib_loader_code", &code);
            assert!(msg.contains("code splice 0x401000..0x401020"), "message was {msg:?}");
            assert!(msg.contains("0x401008..0x401010"), "message was {msg:?}");

            // The PLT's relocations are bound lazily, and a splice over a slot
            // of theirs is how an import is redirected: left alone. (Linked at
            // fixed addresses, so the pointer in the first word is fine.)
            let fixed = if aarch64 { crafted_target_aarch64() } else { crafted_target() };
            let target = with_dynamic(fixed, DT_JMPREL, &both, &[]);
            let (bin, applied) = run_link_on(&target, "rlib_loader_plt", &plain);
            assert_eq!(applied.len(), 1);
            assert_eq!(&bin.data()[0x1808..0x1810], &PLAIN_WORD.to_le_bytes());

            // And a pointer where the target relocates nothing is still the
            // absolute address it always was.
            let target = with_dynamic(pie(), DT_RELA, &[(TABLE_VA, relative, 0x1111)], &[]);
            let msg = link_err_on(&target, "rlib_loader_none", &pointers);
            assert!(msg.contains("adds no dynamic relocations"), "message was {msg:?}");
        }
    }

    /// `loader_slots` reads the three tables the loader applies and keeps the
    /// words that touch a range, however they are encoded.
    #[test]
    fn loader_slots_are_read_from_every_table_and_filtered_by_range() {
        use crate::{LoaderFill, LoaderSlot};
        use goblin::elf::dynamic::DT_RELA;
        let (relative, glob_dat) = dyn_types(false);
        let target = with_dynamic(
            crafted_pie_target(),
            DT_RELA,
            &[
                (TABLE_VA + 0x40, glob_dat, 0),
                (TABLE_VA, relative, 0x1111),
                (0, 0, 0), // R_X86_64_NONE
            ],
            // `TABLE_VA + 0x100`, then the 1st, 3rd and 63rd words after it,
            // then (second bitmap) the 64th.
            &[TABLE_VA + 0x100, 1 << 1 | 1 << 3 | 1 << 63 | 1, 1 << 1 | 1],
        );
        let bin = load(&target);
        let relr = |n: u64| LoaderSlot {
            addr: TABLE_VA + 0x100 + n * 8,
            fill: LoaderFill::BasePlusContents,
        };

        let all = bin.loader_slots(&[(TARGET_BASE, TARGET_BASE + FILE_LEN as u64)]).unwrap();
        assert_eq!(
            all,
            [
                LoaderSlot {
                    addr: TABLE_VA,
                    fill: LoaderFill::BasePlusAddend { addend_off: RELA_OFF + 24 + 16 },
                },
                LoaderSlot { addr: TABLE_VA + 0x40, fill: LoaderFill::Other },
                relr(0),
                relr(1),
                relr(3),
                relr(63),
                relr(64),
            ]
        );

        // A range that only clips a word still has it, one that ends where a
        // word begins does not, and ranges are matched whatever their order.
        let some = bin
            .loader_slots(&[
                (TABLE_VA + 0x100 + 8 * 8, TABLE_VA + 0x100 + 63 * 8 + 1),
                (TABLE_VA + 7, TABLE_VA + 0x40),
            ])
            .unwrap();
        assert_eq!(some, [all[0], relr(63)]);
        assert!(bin.loader_slots(&[]).unwrap().is_empty());
        // No `PT_DYNAMIC`, no loader relocations.
        let bin = load(&crafted_pie_target());
        assert!(bin.loader_slots(&[(TARGET_BASE, TARGET_BASE + 0x2000)]).unwrap().is_empty());
    }

    /// Relaxing is per reference, and so is needing to be. A symbol reached
    /// through the GOT in one place and directly in another -- a function
    /// whose address is taken and which is also called, say -- gets a
    /// synthesized slot for the first reference, and the second has nothing
    /// to do with it. The slot used to be looked up by symbol alone, so in a
    /// position-independent target the direct reference was taken for one
    /// through the slot, found to be on no instruction that can be relaxed,
    /// and refused as writing an absolute address it never wrote.
    ///
    /// `mov rax, [rip + TABLE@GOTPCREL]; lea rcx, [rip + TABLE]; ret`.
    #[test]
    fn test_link_rlib_keeps_a_direct_reference_beside_a_got_one_in_a_pie_target() {
        const CODE: [u8; 15] = [
            0x48, 0x8b, 0x05, 0, 0, 0, 0, // mov rax, [rip + TABLE@GOTPCREL]
            0x48, 0x8d, 0x0d, 0, 0, 0, 0, // lea rcx, [rip + TABLE]
            0xc3, // ret
        ];
        let rlib = build_rlib_table_refs(
            &CODE,
            &[(3, object::elf::R_X86_64_REX_GOTPCRELX), (10, object::elf::R_X86_64_PC32)],
        );
        let (bin, applied) = run_link_on(&crafted_pie_target(), "rlib_pie_got_and_direct", &rlib);
        assert_eq!(applied.len(), 1);

        let d = bin.data();
        assert_eq!(&d[0x1000..0x1003], &[0x48, 0x8d, 0x05], "mov was not relaxed to lea");
        assert_eq!(&d[0x1007..0x100a], &[0x48, 0x8d, 0x0d], "the direct lea was rewritten");
        // Both end up addressing the injected table itself.
        for field in [0x1003, 0x100a] {
            let disp = i32::from_le_bytes(d[field..field + 4].try_into().unwrap());
            let table_va = (TARGET_BASE as i64 + field as i64 + 4 + disp as i64) as u64;
            assert!(table_va >= INJECT_BASE, "{table_va:#x} is not injected data");
            let toff = bin.va_to_offset(table_va).unwrap();
            assert_eq!(&d[toff..toff + table_data().len()], &table_data());
        }
    }

    /// Address of the GOT slot [`with_got_slot`] gives the crafted target.
    const TARGET_GOT_SLOT: u64 = TARGET_BASE + 0x1800;

    /// `target` with a `.dynsym` naming `name` and a `.rela.dyn` holding one
    /// `GLOB_DAT` relocation against it at [`TARGET_GOT_SLOT`]: a GOT slot of
    /// the target's own, the way a shared library has one for each global it
    /// reaches through its GOT. `defined` is the symbol's `st_value` when the
    /// target defines it as well, and `None` when it only imports it.
    ///
    /// The tables are appended past the end of the mapped image, as section
    /// contents nothing loads.
    fn with_got_slot(mut d: Vec<u8>, name: &str, defined: Option<u64>) -> Vec<u8> {
        let w16 = |d: &mut [u8], at: usize, v: u16| d[at..at + 2].copy_from_slice(&v.to_le_bytes());
        let w32 = |d: &mut [u8], at: usize, v: u32| d[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let w64 = |d: &mut [u8], at: usize, v: u64| d[at..at + 8].copy_from_slice(&v.to_le_bytes());

        let mut dynstr = vec![0u8];
        dynstr.extend_from_slice(name.as_bytes());
        dynstr.push(0);
        // STN_UNDEF, then the symbol: STB_GLOBAL | STT_OBJECT.
        let mut dynsym = vec![0u8; 48];
        w32(&mut dynsym, 24, 1);
        dynsym[24 + 4] = (1 << 4) | 1;
        if let Some(value) = defined {
            w16(&mut dynsym, 24 + 6, 1); // any defined section
            w64(&mut dynsym, 24 + 8, value);
        }
        // `e_machine` says which architecture's `GLOB_DAT` it is.
        let glob_dat = match d[0x12] {
            183 => object::elf::R_AARCH64_GLOB_DAT,
            _ => object::elf::R_X86_64_GLOB_DAT,
        };
        let mut rela = vec![0u8; 24];
        w64(&mut rela, 0, TARGET_GOT_SLOT);
        w64(&mut rela, 8, (1 << 32) | glob_dat.0 as u64);
        let shstrtab = b"\0.dynsym\0.dynstr\0.rela.dyn\0.shstrtab\0";

        let (off_dynsym, off_dynstr) = (d.len(), d.len() + dynsym.len());
        let off_rela = (off_dynstr + dynstr.len() + 7) & !7;
        let off_shstr = off_rela + rela.len();
        let shoff = (off_shstr + shstrtab.len() + 7) & !7;
        d.resize(shoff + 5 * 64, 0);
        d[off_dynsym..off_dynstr].copy_from_slice(&dynsym);
        d[off_dynstr..off_dynstr + dynstr.len()].copy_from_slice(&dynstr);
        d[off_rela..off_shstr].copy_from_slice(&rela);
        d[off_shstr..off_shstr + shstrtab.len()].copy_from_slice(shstrtab);

        // (sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize)
        let shdrs = [
            (1, 11, off_dynsym, dynsym.len(), 2, 24), // .dynsym -> .dynstr
            (9, 3, off_dynstr, dynstr.len(), 0, 0),   // .dynstr
            (17, 4, off_rela, rela.len(), 1, 24),     // .rela.dyn -> .dynsym
            (27, 3, off_shstr, shstrtab.len(), 0, 0), // .shstrtab
        ];
        for (i, (name, kind, off, size, link, entsize)) in shdrs.into_iter().enumerate() {
            let sh = shoff + (i + 1) * 64;
            w32(&mut d, sh, name);
            w32(&mut d, sh + 4, kind);
            w64(&mut d, sh + 24, off as u64);
            w64(&mut d, sh + 32, size as u64);
            w32(&mut d, sh + 40, link);
            w64(&mut d, sh + 56, entsize);
        }
        w64(&mut d, 0x28, shoff as u64); // e_shoff
        w16(&mut d, 0x3a, 64); // e_shentsize
        w16(&mut d, 0x3c, 5); // e_shnum
        w16(&mut d, 0x3e, 4); // e_shstrndx
        d
    }

    /// An rlib whose 8-byte splice loads `name`'s address out of the GOT
    /// (`mov rax, [rip + name@GOTPCREL]`), `name` being left undefined for the
    /// target to provide -- an `extern` static, as rustc compiles one.
    fn build_rlib_got_extern(name: &str) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let sym = obj.add_symbol(Symbol {
            name: name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Linkage,
            weak: false,
            section: WSection::Undefined,
            flags: SymbolFlags::None,
        });
        let sec = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], sec, SectionKind::Text);
        obj.append_section_data(rspl, &GOT_SPLICE_CODE, 16);
        obj.add_relocation(
            rspl,
            Relocation {
                offset: 3,
                symbol: sym,
                addend: -4,
                flags: RelocationFlags::Elf { r_type: object::elf::R_X86_64_REX_GOTPCRELX },
            },
        )
        .unwrap();
        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// A GOT reference to a global the target reaches through a GOT slot of
    /// its own has to load through that slot, not be relaxed to the address
    /// the target defines the global at.
    ///
    /// In a shared library the two differ. An executable that reads a global
    /// of the library directly gets its own copy of it (a copy relocation),
    /// and the loader points the library's slot at that copy, so the library's
    /// own code uses the copy too. Relaxing the splice's load bound it to the
    /// library's definition, a variable nothing else in the process used: a
    /// splice that updated a counter left the executable reading the old value.
    ///
    /// When the target only imports the global (`stdout` in a library, say),
    /// the slot is the one place it can be reached at all. That used to be
    /// reported as a symbol the target "neither defines nor imports".
    #[test]
    fn test_link_rlib_loads_through_the_targets_own_got_slot() {
        for (tag, defined) in [
            ("rlib_got_preempt", Some(TARGET_BASE + 0x1900)),
            ("rlib_got_import", None),
        ] {
            for target in [crafted_target(), crafted_pie_target()] {
                let target = with_got_slot(target, "counter", defined);
                let (bin, applied) = run_link_on(&target, tag, &build_rlib_got_extern("counter"));
                assert_eq!(applied.len(), 1);

                let d = bin.data();
                assert_eq!(&d[0x1000..0x1003], &[0x48, 0x8b, 0x05], "{tag}: load was relaxed");
                let disp = i32::from_le_bytes(d[0x1003..0x1007].try_into().unwrap());
                let slot = (SPLICE_VA as i64 + 7 + disp as i64) as u64;
                assert_eq!(slot, TARGET_GOT_SLOT, "{tag}: load does not use the target's slot");
            }
        }
    }

    /// A function the target imports without a PLT stub -- every import of
    /// one built with `-fno-plt`, which calls through the GOT itself -- has no
    /// address in the target, only the GOT slot the loader fills in. A call
    /// to one was refused as a symbol the target "neither defines nor
    /// imports", though `nm -D` lists it. It has to go through a stub in the
    /// injected segment that jumps to whatever that slot holds, addressed
    /// PC-relatively so a position-independent target needs nothing more.
    ///
    /// On aarch64 that holds for every instruction that branches to a symbol,
    /// not only `bl`: hand-written assembly tail-calls an import from a `cbz`
    /// or a `tbz` as readily, and the stub is as much somewhere to branch to
    /// for those.
    #[test]
    fn test_link_rlib_calls_a_got_only_import_through_a_stub() {
        let pie = |mut d: Vec<u8>| {
            d[0x10..0x12].copy_from_slice(&goblin::elf::header::ET_DYN.to_le_bytes());
            d
        };
        let word = |d: &[u8], at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());

        // (relocation, the instruction's fixed bits and their value, then the
        // position and width of the immediate that counts instructions)
        let branches = [
            (object::elf::R_AARCH64_CALL26, 0xfc00_0000u32, 0x9400_0000u32, 0, 26), // bl
            (object::elf::R_AARCH64_CONDBR19, 0xff00_001f, 0x3400_0000, 5, 19), // cbz w0
            (object::elf::R_AARCH64_TSTBR14, 0xfff8_001f, 0x3600_0000, 5, 14), // tbz w0, #0
        ];
        for (target, (r_type, fixed, opcode, shift, bits)) in
            [crafted_target_aarch64(), pie(crafted_target_aarch64())]
                .into_iter()
                .flat_map(|target| branches.map(|branch| (target.clone(), branch)))
        {
            let target = with_got_slot(target, "puts", None);
            let rlib = build_rlib_call(true, "puts", r_type);
            let (bin, applied) = run_link_on(&target, "rlib_stub_a64", &rlib);
            assert_eq!(applied.len(), 1);
            let d = bin.data();

            let branch = word(d, 0x1000);
            assert_eq!(branch & fixed, opcode, "relocation type {}: opcode", r_type.0);
            let imm = (((branch >> shift) as i32) << (32 - bits)) >> (32 - bits);
            let stub_va = (SPLICE_VA as i64 + imm as i64 * 4) as u64;
            assert!(stub_va >= INJECT_BASE, "the call does not go to the injected segment");
            let stub = bin.va_to_offset(stub_va).unwrap();

            // adrp x16, slot; ldr x16, [x16, :lo12:slot]; br x16
            let adrp = word(d, stub);
            assert_eq!(adrp & 0x9f00_001f, 0x9000_0010, "adrp x16");
            let imm21 = (((adrp >> 5) & 0x7ffff) << 2 | (adrp >> 29) & 3) as i64;
            let page = (stub_va & !0xfff) as i64 + ((imm21 << 43) >> 43) * 0x1000;
            let ldr = word(d, stub + 4);
            assert_eq!(ldr & 0xffc0_03ff, 0xf940_0210, "ldr x16, [x16, #imm]");
            let lo12 = ((ldr >> 10) & 0xfff) as i64 * 8;
            assert_eq!((page + lo12) as u64, TARGET_GOT_SLOT, "stub loads another slot");
            assert_eq!(word(d, stub + 8), 0xd61f_0200, "br x16");
        }

        for target in [crafted_target(), crafted_pie_target()] {
            let target = with_got_slot(target, "puts", None);
            let rlib = build_rlib_call(false, "puts", object::elf::R_X86_64_PLT32);
            let (bin, applied) = run_link_on(&target, "rlib_stub_x64", &rlib);
            assert_eq!(applied.len(), 1);
            let d = bin.data();

            assert_eq!(d[0x1000], 0xe8, "call opcode");
            let stub_va = (SPLICE_VA as i64 + 5 + word(d, 0x1001) as i32 as i64) as u64;
            assert!(stub_va >= INJECT_BASE, "the call does not go to the injected segment");
            let stub = bin.va_to_offset(stub_va).unwrap();

            // jmp [rip + slot]
            assert_eq!(&d[stub..stub + 2], &[0xff, 0x25], "jmp [rip + disp32]");
            let slot = (stub_va as i64 + 6 + word(d, stub + 2) as i32 as i64) as u64;
            assert_eq!(slot, TARGET_GOT_SLOT, "stub jumps through another slot");
        }
    }

    /// The stub is only for a name with nowhere else to call. A function the
    /// target defines and also has a GOT slot for, as a shared library does
    /// for each function it exports, is still called where it is defined.
    #[test]
    fn test_link_rlib_calls_a_definition_rather_than_its_got_slot() {
        let helper = TARGET_BASE + 0x1900;
        let target = with_got_slot(crafted_target(), "helper", Some(helper));
        let rlib = build_rlib_call(false, "helper", object::elf::R_X86_64_PLT32);
        let (bin, _) = run_link_on(&target, "rlib_stub_defined", &rlib);

        let d = bin.data();
        let disp = i32::from_le_bytes(d[0x1001..0x1005].try_into().unwrap());
        assert_eq!((SPLICE_VA as i64 + 5 + disp as i64) as u64, helper);
        let elf = goblin::elf::Elf::parse(d).unwrap();
        assert!(
            !elf.program_headers.iter().any(|ph| ph.p_vaddr == INJECT_BASE),
            "nothing should have been injected"
        );
    }

    /// rustc compiles `==` between byte slices into `bcmp` and a large copy
    /// into `memcpy`, but a C target compares with `memcmp` and may copy only
    /// with `memmove`, either of which does the job. A splice that compared
    /// two slices was refused against a target importing `memcmp`; the call
    /// has to land on what the target offers for the stand-in instead, its
    /// definition or, for a GOT-only import, a stub through its slot.
    #[test]
    fn test_link_rlib_binds_a_libcall_to_the_stand_in_the_target_offers() {
        let defined = TARGET_BASE + 0x1900;
        for (called, offered) in [("bcmp", "memcmp"), ("memcpy", "memmove")] {
            let rlib = build_rlib_call(false, called, object::elf::R_X86_64_PLT32);

            let target = with_got_slot(crafted_target(), offered, Some(defined));
            let (bin, applied) = run_link_on(&target, "rlib_stand_in_defined", &rlib);
            assert_eq!(applied.len(), 1);
            let disp = i32::from_le_bytes(bin.data()[0x1001..0x1005].try_into().unwrap());
            assert_eq!((SPLICE_VA as i64 + 5 + disp as i64) as u64, defined, "{called}");

            let target = with_got_slot(crafted_target(), offered, None);
            let (bin, applied) = run_link_on(&target, "rlib_stand_in_got", &rlib);
            assert_eq!(applied.len(), 1);
            let d = bin.data();
            let disp = i32::from_le_bytes(d[0x1001..0x1005].try_into().unwrap());
            let stub_va = (SPLICE_VA as i64 + 5 + disp as i64) as u64;
            assert!(stub_va >= INJECT_BASE, "{called}: the call does not go to a stub");
            let stub = bin.va_to_offset(stub_va).unwrap();
            assert_eq!(&d[stub..stub + 2], &[0xff, 0x25], "{called}: jmp [rip + disp32]");
            let disp = i32::from_le_bytes(d[stub + 2..stub + 6].try_into().unwrap());
            assert_eq!((stub_va as i64 + 6 + disp as i64) as u64, TARGET_GOT_SLOT, "{called}");
        }
    }

    /// The substitution only runs one way: `memcmp`'s sign is part of its
    /// result and `bcmp`'s is not, and `memmove` promises more than `memcpy`.
    /// A target offering only the narrower routine leaves the call refused,
    /// naming the routine the splice needs.
    #[test]
    fn test_link_rlib_does_not_bind_a_libcall_to_a_narrower_routine() {
        for (called, offered) in [("memcmp", "bcmp"), ("memmove", "memcpy")] {
            let rlib = build_rlib_call(false, called, object::elf::R_X86_64_PLT32);
            let target = with_got_slot(crafted_target(), offered, Some(TARGET_BASE + 0x1900));
            let err = link_err_on(&target, "rlib_no_stand_in", &rlib);
            assert!(err.contains(&format!("unresolved external symbol \"{called}\"")), "{err}");
        }
    }

    /// A stub is somewhere to branch to and nothing else, so only a call or a
    /// jump gets one. Any other reference to a GOT-only import has no address
    /// to resolve to, and the refusal has to say the target does import the
    /// name, not that it "neither defines nor imports" it.
    #[test]
    fn test_link_rlib_refuses_a_non_call_reference_to_a_got_only_import() {
        let rlib_path = temp_path("rlib_stub_not_a_call");
        let rlib = build_rlib_call(false, "puts", object::elf::R_X86_64_PC32);
        fs::write(&rlib_path, rlib).unwrap();
        let mut bin = load(&with_got_slot(crafted_target(), "puts", None));
        let err = format!("{:#}", link_rlib(&mut bin, &rlib_path).unwrap_err());
        fs::remove_file(&rlib_path).ok();

        assert!(err.contains("\"puts\""), "{err}");
        assert!(
            err.contains(&format!("only through the GOT slot at {TARGET_GOT_SLOT:#x}")),
            "{err}"
        );
        assert!(!err.contains("neither defines nor imports"), "{err}");
    }

    /// Link `rlib` into the crafted target and return the error it must produce.
    fn link_err(tag: &str, rlib: &[u8]) -> String {
        link_err_on(&crafted_target(), tag, rlib)
    }

    /// [`link_err`] against a target of the caller's choosing, which the
    /// refusal must also have left exactly as it was.
    fn link_err_on(target: &[u8], tag: &str, rlib: &[u8]) -> String {
        let rlib_path = temp_path(tag);
        fs::write(&rlib_path, rlib).unwrap();
        let mut bin = load(target);
        let result = link_rlib(&mut bin, &rlib_path);
        fs::remove_file(&rlib_path).ok();
        assert_eq!(bin.data(), target, "a refused link modified the target");
        match result {
            Ok(applied) => panic!("expected an error, linked {} splice(s)", applied.len()),
            Err(e) => format!("{e:#}"),
        }
    }

    /// Two `#[Splice]` items given the same `begin`/`end` ask for the same
    /// section name, which rustc merges within a codegen unit: one section
    /// holding both bodies end to end, and only the member's symbol table left
    /// to show that there were two. Spliced, the target runs the first item
    /// with the second sitting dead behind it, reported as one success.
    ///
    /// Built here as rustc leaves it -- one `.rspl.*` section with two global
    /// definitions in it -- because that is the only shape
    /// [`check_one_item_per_splice`] can see the mistake in.
    fn build_rlib_two_items() -> Vec<u8> {
        use object::write::{Object, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, SectionKind, SymbolFlags, SymbolKind,
            SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        // The merge: `beta`'s body appended to `alpha`'s, in one section.
        obj.append_section_data(rspl, &HELPER_CODE, 16);
        obj.append_section_data(rspl, &HELPER_CODE, 1);
        // Named out of alphabetical order, so the sorted report is visibly not
        // just the symbol table's own order.
        for (sym_name, value) in [(&b"beta"[..], 0u64), (&b"alpha"[..], HELPER_CODE.len() as u64)] {
            obj.add_symbol(Symbol {
                name: sym_name.to_vec(),
                value,
                size: HELPER_CODE.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: WSection::Section(rspl),
                flags: SymbolFlags::None,
            });
        }
        ar_wrap("splice.o", &obj.write().unwrap())
    }

    /// The raw section-table scan has to find exactly what the generic walk
    /// finds: the sections whose name *starts* with `.rspl.`, and nothing
    /// that merely contains it or shares a shorter prefix with it.
    #[test]
    fn splice_candidates_agree_with_the_generic_walk() {
        use object::write::Object;
        use object::{Architecture, BinaryFormat, Endianness, SectionKind};

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let names: [&[u8]; 6] = [
            b".text.rspl.401000.401020", // contains, does not start with
            b".rspl.401000.401020",
            b".rspl",            // the prefix minus its dot
            b".rspl_401000",     // a different sixth byte
            b".rspl.",           // nothing but the prefix
            b".rodata.rspl.table",
        ];
        for name in names {
            let sec = obj.add_section(vec![], name.to_vec(), SectionKind::Text);
            obj.append_section_data(sec, &[0x90; 4], 1);
        }
        let bytes = obj.write().unwrap();
        let file = object::File::parse(&*bytes).unwrap();

        let generic: Vec<object::SectionIndex> = file
            .sections()
            .filter(|s| matches!(s.name_bytes(), Ok(n) if n.starts_with(b".rspl.")))
            .map(|s| s.index())
            .collect();
        assert_eq!(generic.len(), 2, "the crafted object should hold two matches");
        assert_eq!(splice_candidates(&file), generic);
    }

    /// A `.rspl.` section whose name is not UTF-8 cannot name a range, and is
    /// refused rather than entered as a splice without one (which used to
    /// panic once the layout asked for the range).
    #[test]
    fn test_link_rlib_rejects_non_utf8_splice_name() {
        use object::write::Object;
        use object::{Architecture, BinaryFormat, Endianness, SectionKind};

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let sec = obj.add_section(vec![], b".rspl.401000.4010\xff0".to_vec(), SectionKind::Text);
        obj.append_section_data(sec, &[0x90; 4], 1);
        let rlib = ar_wrap("splice.o", &obj.write().unwrap());

        let msg = link_err("rlib_non_utf8", &rlib);
        assert!(msg.contains("could not be read"), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.4010\u{fffd}0"), "message was {msg:?}");
    }

    #[test]
    fn test_link_rlib_rejects_two_items_sharing_a_splice_section() {
        let msg = link_err("rlib_two_items", &build_rlib_two_items());
        assert!(msg.contains("2 `#[Splice]` items"), "message was {msg:?}");
        assert!(msg.contains("alpha, beta"), "message was {msg:?}");
        assert!(msg.contains("0x401000..0x401020"), "message was {msg:?}");
    }

    /// A single item in a splice section is not a collision, however many local
    /// symbols rustc leaves pointing into it -- the section symbol, and the
    /// `$x`/`$d` mapping symbols an aarch64 object carries.
    #[test]
    fn test_link_rlib_accepts_one_item_with_local_symbols() {
        let (_, applied) = run_link(&build_rlib(SPLICE_VA + 0x20));
        assert_eq!(applied.len(), 1);
    }

    /// `end - begin` is used as the length of the replaced region throughout, so
    /// a reversed range (easy to produce: `begin`/`end` are hand-typed hex
    /// addresses) underflows into a region spanning nearly the whole address
    /// space. That then overflows `patch_bytes`' bounds check instead of failing
    /// it, and the NOP fill runs off the end of the image.
    #[test]
    fn test_link_rlib_rejects_reversed_splice_range() {
        let msg = link_err("rlib_reversed", &build_rlib(SPLICE_VA - 8));
        assert!(msg.contains("reversed"), "message was {msg:?}");
        assert!(msg.contains("0x401000..0x400ff8"), "message was {msg:?}");
    }

    /// A splice whose region runs off the end of the segment that maps its
    /// `begin` must be refused.
    ///
    /// Only `begin` used to be translated, and the region length was then
    /// written from there — so the part of the region past the segment's
    /// file-backed data landed on file bytes belonging to something else, while
    /// the addresses it was meant for were never touched. On a real target that
    /// silently rewrote the symbol table (a `static` splice whose range overshot
    /// `.data` into `.bss`) or, for a longer overshoot, the next segment's
    /// `.dynamic` and `.got`, leaving a binary that segfaults in the loader —
    /// and `resplice` reported a successful splice either way.
    #[test]
    fn test_link_rlib_rejects_splice_past_its_segment() {
        // Shrink the target's PT_LOAD so its file-backed data stops at
        // 0x401010, leaving the 0x20-byte splice region half outside it. The
        // image is still 0x2000 bytes, so the write itself would fit in the
        // file: nothing downstream would notice.
        let mut target = crafted_target();
        for field in [32, 40] {
            // p_filesz, p_memsz of the first program header (at offset 64).
            target[64 + field..64 + field + 8].copy_from_slice(&0x1010u64.to_le_bytes());
        }

        let rlib_path = temp_path("rlib_past_segment");
        fs::write(&rlib_path, build_rlib(SPLICE_VA + 0x20)).unwrap();
        let mut bin = load(&target);
        let result = link_rlib(&mut bin, &rlib_path);
        fs::remove_file(&rlib_path).ok();

        let msg = format!("{:#}", result.expect_err("expected an error"));
        assert!(msg.contains("splice 0x401000..0x401020"), "message was {msg:?}");
        assert!(msg.contains("file-backed data only for"), "message was {msg:?}");
        assert!(msg.contains("0x400000..0x401010"), "message was {msg:?}");
        // Refused before anything was written over the target's own bytes.
        assert_eq!(&bin.data()[0x1000..0x1020], &[0xcc; 0x20], "target was patched");

        // The same splice is still applied when the segment does cover it.
        let (bin, applied) = run_link(&build_rlib(SPLICE_VA + 0x20));
        assert_eq!(applied.len(), 1);
        assert_ne!(&bin.data()[0x1000..0x1020], &[0xcc; 0x20]);
    }

    /// A reference that cannot reach the injected segment must be refused
    /// rather than written with its high bits dropped.
    ///
    /// Nothing malformed is needed to get there. The injected segment holds the
    /// splice's helpers and constants, so every reference into it is relative
    /// to the splice site, and on x86-64 those fields are 32 bits wide -- an
    /// `--inject-base` more than 2GB away (the README's whole reason for the
    /// flag is placing the segment somewhere known-free, which on a 64-bit
    /// target is easily that far) does not fit in them. The truncated
    /// displacement pointed the call at an unrelated address -- address 0, for
    /// the base used here -- and `resplice` reported a successful splice.
    /// aarch64 refused the same link from the start, since its branch encoder
    /// range-checks; this was the rest of the encoders catching up.
    #[test]
    fn test_link_rlib_rejects_references_beyond_their_field() {
        /// 4GB: free in the crafted target's address space, and far enough from
        /// the splice site that no 32-bit field can span the distance.
        const FAR: u64 = 0x1_0000_0000;

        // Link `rlib` with the injected segment pinned at `base`.
        let link_at = |tag: &str, rlib: &[u8], base: u64| {
            let rlib_path = temp_path(tag);
            fs::write(&rlib_path, rlib).unwrap();
            let mut bin = load(&crafted_target());
            bin.set_injected_base(Some(base));
            let result = link_rlib(&mut bin, &rlib_path);
            fs::remove_file(&rlib_path).ok();
            (bin, result)
        };

        // A splice that fits its region stays at `begin` and calls its injected
        // helper through a PLT32 displacement.
        let (bin, result) = link_at("rlib_far", &build_rlib(SPLICE_VA + 0x20), FAR);
        let msg = format!("{:#}", result.expect_err("expected an error"));
        assert!(msg.contains("does not fit"), "message was {msg:?}");
        assert!(msg.contains("signed 32-bit"), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
        assert_eq!(&bin.data()[0x1000..0x1020], &[0xcc; 0x20], "target was patched");

        // An oversized one is relocated into the segment instead, and the jump
        // written at `begin` to reach it has the same 32-bit displacement.
        let (bin, result) = link_at("rlib_far_tramp", &build_rlib(SPLICE_VA + 8), FAR);
        let msg = format!("{:#}", result.expect_err("expected an error"));
        assert!(msg.contains("does not fit"), "message was {msg:?}");
        assert!(msg.contains("trampoline at 0x401000"), "message was {msg:?}");
        assert_eq!(&bin.data()[0x1000..0x1008], &[0xcc; 8], "target was patched");

        // A base that is within reach still links, both ways: the check must
        // not refuse the distances a real splice actually spans.
        for end in [SPLICE_VA + 0x20, SPLICE_VA + 8] {
            let (_, result) = link_at("rlib_near", &build_rlib(end), 0x1000_0000);
            assert_eq!(result.unwrap().len(), 1);
        }
    }

    /// A relocation whose field lies outside the section it belongs to must be
    /// refused. Applying it would write into whatever section happens to follow
    /// in the injected blob -- the splice's own data relocated to the wrong
    /// place, with `resplice` reporting success.
    #[test]
    fn test_link_rlib_rejects_out_of_section_relocation() {
        // The `static` is 8 bytes, so an 8-byte pointer field at offset 8 is
        // entirely past its end.
        let msg = link_err("rlib_oob_reloc", &build_rlib_relro(".data.rel.ro.NAMES", 8));
        assert!(msg.contains("runs past the end"), "message was {msg:?}");
        assert!(msg.contains(".data.rel.ro.NAMES"), "message was {msg:?}");
    }

    /// Rewrite the `sh_addralign` of a named section of an ELF64 object member.
    /// `object`'s writer only emits the alignments it is given, so a value an
    /// rlib can actually hold has to be written into the header by hand.
    fn set_section_align(member: &mut [u8], name: &str, align: u64) {
        let shoff = u64::from_le_bytes(member[0x28..0x30].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(member[0x3a..0x3c].try_into().unwrap()) as usize;
        let index = {
            let parsed = object::File::parse(&*member).unwrap();
            parsed
                .sections()
                .find(|s| matches!(s.name(), Ok(n) if n == name))
                .expect("section to realign")
                .index()
                .0
        };
        // Elf64_Shdr::sh_addralign sits at offset 48 of the entry.
        let at = shoff + index * shentsize + 48;
        member[at..at + 8].copy_from_slice(&align.to_le_bytes());
    }

    /// An injected section's alignment comes out of the rlib's section headers
    /// and is used to pad the blob the segment is built from. It was taken on
    /// trust as a power of two of a sane size, and is neither by construction.
    ///
    /// `u64::MAX` overflowed the `len + align - 1` the padding was computed
    /// with, which rounded the blob *down* instead of up: `Vec::resize` then
    /// truncated away the sections already laid out, the next section was
    /// written over their offsets, and every reference to them was relocated to
    /// an address now holding someone else's bytes -- a patched binary reading
    /// the wrong data, reported as a successful splice. (In a release build,
    /// where that sum wraps rather than panicking.)
    #[test]
    fn test_link_rlib_rejects_unusable_section_alignment() {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        // A splice reading an injected `.rodata.table`, whose alignment is then
        // rewritten to `align`.
        let build = |align: u64| -> Vec<u8> {
            let mut obj =
                Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);

            let table = table_data();
            let rodata =
                obj.add_section(vec![], b".rodata.table".to_vec(), SectionKind::ReadOnlyData);
            obj.append_section_data(rodata, &table, 16);
            let table_sym = obj.add_symbol(Symbol {
                name: b"TABLE".to_vec(),
                value: 0,
                size: table.len() as u64,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: WSection::Section(rodata),
                flags: SymbolFlags::None,
            });

            let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
            let rspl = obj.add_section(vec![], name, SectionKind::Text);
            obj.append_section_data(rspl, &PTR_SPLICE_CODE, 16);
            obj.add_relocation(
                rspl,
                Relocation {
                    offset: 3,
                    symbol: table_sym,
                    addend: -4,
                    flags: RelocationFlags::Elf {
                        r_type: object::elf::R_X86_64_PC32,
                    },
                },
            )
            .unwrap();

            let mut member = obj.write().unwrap();
            set_section_align(&mut member, ".rodata.table", align);
            ar_wrap("splice.o", &member)
        };

        // Not a power of two, so the padding mask rounds to something that is
        // not a multiple of the alignment either -- and `u64::MAX` wrapped the
        // sum outright, truncating the blob.
        for (tag, align) in [("rlib_align_wrap", u64::MAX), ("rlib_align_odd", 24)] {
            let msg = link_err(tag, &build(align));
            assert!(msg.contains("not a power of two"), "message was {msg:?}");
            assert!(msg.contains(".rodata.table"), "message was {msg:?}");
        }

        // A power of two the injected base does not have: no amount of padding
        // inside the segment can align a section the base itself is not aligned
        // for, and the padding alone would be a terabyte of zeroes.
        let msg = link_err("rlib_align_huge", &build(1 << 40));
        assert!(msg.contains("not a multiple of it"), "message was {msg:?}");
        assert!(msg.contains("0x10000000000"), "message was {msg:?}");

        // What rustc emits still links, with the alignment it asked for.
        let (bin, applied) = run_link(&build(16));
        assert_eq!(applied.len(), 1);
        let d = bin.data();
        let disp = i32::from_le_bytes(d[0x1003..0x1007].try_into().unwrap());
        let table_va = (SPLICE_VA as i64 + 3 + 4 + disp as i64) as u64;
        assert!(table_va >= INJECT_BASE, "table not injected");
        assert_eq!(table_va % 16, 0, "table is not 16-byte aligned: {table_va:#x}");
        let toff = bin.va_to_offset(table_va).unwrap();
        assert_eq!(&d[toff..toff + table_data().len()], &table_data());
    }

    /// A `#[Splice]` on a `static` lands in a non-executable section and
    /// replaces its range byte-for-byte. Neither of the sizing moves available
    /// to code works for it: an oversized one would be trampolined, writing a
    /// branch instruction where the target expects a table, and an undersized
    /// one would have the tail of its range filled with NOP instructions.
    /// Both report success, so both have to be refused up front.
    #[test]
    fn test_link_rlib_rejects_missized_data_splice() {
        use object::write::Object;
        use object::{Architecture, BinaryFormat, Endianness, SectionKind};

        // An 8-byte range holding `bytes` as read-only data, not code.
        let build = |bytes: &[u8]| {
            let mut obj =
                Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
            let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 8).into_bytes();
            let sec = obj.add_section(vec![], name, SectionKind::ReadOnlyData);
            obj.append_section_data(sec, bytes, 8);
            ar_wrap("splice.o", &obj.write().unwrap())
        };

        let msg = link_err("rlib_data_oversize", &build(&[0xaa; 16]));
        assert!(msg.contains("data splice"), "message was {msg:?}");
        assert!(msg.contains("16 bytes"), "message was {msg:?}");
        assert!(msg.contains("0x401000..0x401008"), "message was {msg:?}");

        let msg = link_err("rlib_data_undersize", &build(&[0xaa; 4]));
        assert!(msg.contains("data splice"), "message was {msg:?}");
        assert!(msg.contains("4 bytes"), "message was {msg:?}");

        // An exact fit is still patched straight over the range, and the byte
        // just past it is left alone.
        let data = [0xde, 0xad, 0xbe, 0xef, 0x11, 0x22, 0x33, 0x44];
        let (bin, applied) = run_link(&build(&data));
        assert_eq!(applied.len(), 1);
        assert!(!applied[0].trampoline);
        assert_eq!(&bin.data()[0x1000..0x1008], &data);
        assert_eq!(bin.data()[0x1008], 0xcc, "past the range, untouched");
    }

    /// Two splices over the same bytes: each NOP-fills the whole of its region,
    /// so applying both leaves one of them half-overwritten. Which one depends
    /// on section visit order, so this has to be an error, not a coin flip.
    #[test]
    fn test_link_rlib_rejects_overlapping_splices() {
        use object::write::Object;
        use object::{Architecture, BinaryFormat, Endianness, SectionKind};

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        for (begin, end) in [(SPLICE_VA, SPLICE_VA + 0x10), (SPLICE_VA + 8, SPLICE_VA + 0x18)] {
            let name = format!(".rspl.{begin:x}.{end:x}").into_bytes();
            let sec = obj.add_section(vec![], name, SectionKind::Text);
            obj.append_section_data(sec, &[0xc3], 1); // ret
        }
        let rlib = ar_wrap("splice.o", &obj.write().unwrap());

        let msg = link_err("rlib_overlap", &rlib);
        assert!(msg.contains("overlap"), "message was {msg:?}");
        assert!(
            msg.contains("0x401000..0x401010") && msg.contains("0x401008..0x401018"),
            "message was {msg:?}"
        );
    }

    /// Two `#[Splice]` items given the same `begin`/`end` ask for the same
    /// `.rspl.<begin>.<end>` section, and rustc merges them when they land in
    /// the same codegen unit -- one section holding both functions, with a
    /// global symbol apiece. That is exactly what rustc produces for
    ///
    /// ```ignore
    /// #[Splice(begin = 0x401000, end = 0x401020)]
    /// pub extern "C" fn first() -> i32 { 42 }
    /// #[Splice(begin = 0x401000, end = 0x401020)]
    /// pub extern "C" fn second() -> i32 { 43 }
    /// ```
    ///
    /// which compiles without complaint. The concatenation was then spliced
    /// over the range as if it were one replacement: the target ran `first` and
    /// carried `second` as dead bytes behind it, and `resplice` reported one
    /// successful splice of twice the expected size. The same pair in different
    /// codegen units is caught as overlapping patches, so only the merged case
    /// slipped through.
    #[test]
    fn test_link_rlib_rejects_two_splices_sharing_a_section() {
        use object::write::{Object, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, SectionKind, SymbolFlags, SymbolKind,
            SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let sec = obj.add_section(vec![], name, SectionKind::Text);
        // What the merge leaves behind: both bodies end to end, each with its
        // own `no_mangle` global symbol.
        let bodies = [
            ("second", [0xb8, 43, 0, 0, 0, 0xc3]), // mov eax,43; ret
            ("first", [0xb8, 42, 0, 0, 0, 0xc3]),  // mov eax,42; ret
        ];
        for (fn_name, body) in bodies {
            let value = obj.append_section_data(sec, &body, 1);
            obj.add_symbol(Symbol {
                name: fn_name.as_bytes().to_vec(),
                value,
                size: body.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: WSection::Section(sec),
                flags: SymbolFlags::None,
            });
        }

        let msg = link_err("rlib_shared_section", &ar_wrap("splice.o", &obj.write().unwrap()));
        assert!(msg.contains("2 `#[Splice]` items"), "message was {msg:?}");
        // Both are named, in a fixed order rather than the symbol table's.
        assert!(msg.contains("first, second"), "message was {msg:?}");
        assert!(msg.contains("0x401000..0x401020"), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");

        // One item per section is still fine, symbol and all.
        let (_, applied) = run_link(&build_rlib(SPLICE_VA + 0x20));
        assert_eq!(applied.len(), 1);
    }

    /// A section whose contents `object` refuses to read must be an error.
    ///
    /// The read failure used to be swallowed, leaving the section with zero
    /// bytes: a splice with nothing to relocate was then patched as an empty
    /// replacement, so `patch_bytes` NOP-filled the whole of `[begin, end)` and
    /// the target fell straight through the function that used to be there --
    /// reported as a successful splice.
    #[test]
    fn test_link_rlib_rejects_unreadable_section_contents() {
        use object::write::Object;
        use object::{Architecture, BinaryFormat, Endianness, SectionKind};

        // A self-contained splice: no relocations, so nothing else would have
        // noticed that its bytes never arrived.
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let sec = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(sec, &[0xb8, 42, 0, 0, 0, 0xc3], 1); // mov eax,42; ret
        let mut member = obj.write().unwrap();

        // Damage the section header so its contents run past the end of the
        // member, as a truncated rlib's would. The member still parses: only
        // reading that one section's bytes fails.
        let shoff = u64::from_le_bytes(member[0x28..0x30].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(member[0x3a..0x3c].try_into().unwrap()) as usize;
        let index = {
            let parsed = object::File::parse(&*member).unwrap();
            parsed
                .sections()
                .find(|s| matches!(s.name(), Ok(n) if n.starts_with(".rspl.")))
                .unwrap()
                .index()
                .0
        };
        // Elf64_Shdr::sh_size sits at offset 32 of the entry.
        let sh_size = shoff + index * shentsize + 32;
        member[sh_size..sh_size + 8].copy_from_slice(&u64::MAX.to_le_bytes());

        let msg = link_err("rlib_unreadable", &ar_wrap("splice.o", &member));
        assert!(msg.contains("failed to read the contents"), "message was {msg:?}");
        assert!(msg.contains(".rspl.401000.401020"), "message was {msg:?}");
    }

    /// An archive member `object` cannot parse must be an error when it is one
    /// resplice was supposed to read, and skipped only when it is not an object
    /// file at all.
    ///
    /// Every unparseable member used to be skipped, which hid a damaged one:
    /// the splices compiled into it, and the helpers its siblings reference in
    /// it, were simply absent from the link. resplice patched whatever the
    /// members that did parse carried, reported exactly that many as applied,
    /// and exited successfully -- so a damaged rlib left the target partly
    /// unpatched with nothing anywhere saying so.
    #[test]
    fn test_link_rlib_rejects_unparseable_member() {
        // A member that really is an ELF object, with a splice in it, whose
        // section-header table points past its end: a truncated member's
        // damage. Its container format is still recognizable, so the failure is
        // in its contents rather than in what it claims to be.
        let mut damaged = build_obj_sym_value(0);
        damaged[0x28..0x30].copy_from_slice(&u64::MAX.to_le_bytes()); // e_shoff
        assert!(object::File::parse(&*damaged).is_err(), "member still parses");

        let msg = link_err("rlib_bad_member", &ar_wrap("splice.o", &damaged));
        assert!(msg.contains("failed to parse archive member"), "message was {msg:?}");
        assert!(msg.contains("\"splice.o\""), "message was {msg:?}");

        // The same member alongside one that links: refused all the same, since
        // a run that patches only the splices that survived is the thing being
        // refused.
        let good = build_obj_sym_value(0);
        let rlib = ar_wrap_many(&[("good.o", &good), ("splice.o", &damaged)]);
        let msg = link_err("rlib_bad_member_2", &rlib);
        assert!(msg.contains("\"splice.o\""), "message was {msg:?}");

        // LLVM bitcode in a `*.o` member -- what link-time optimization
        // produces -- is a container `object` does not read at all, so only the
        // member's name says it was meant to hold compiled splices.
        //
        // What the message has to name is `lto` in the Cargo profile: that is
        // how a user gets here (`lto = true` next to the `panic = "abort"` the
        // README asks for), and blaming only `-C linker-plugin-lto` used to
        // send them back to the `cargo build --release` that produced the rlib.
        let mut bitcode = Vec::from(&b"BC\xc0\xde"[..]);
        bitcode.extend_from_slice(&[0u8; 64]);
        let msg = link_err("rlib_bitcode", &ar_wrap("splice.o", &bitcode));
        assert!(msg.contains("LLVM bitcode"), "message was {msg:?}");
        assert!(msg.contains("lto = false"), "message was {msg:?}");
        assert!(!msg.contains("a plain `cargo build --release` does"), "message was {msg:?}");

        // A member that is neither an object file nor named like one is still
        // skipped: rustc's metadata member is exactly that, and refusing it
        // would refuse every rlib.
        let mut rmeta = Vec::from(&b"rust\0\0\0\0"[..]);
        rmeta.extend_from_slice(&[0xab; 64]);
        let rlib = ar_wrap_many(&[("lib.rmeta", &rmeta), ("splice.o", &good)]);
        let (bin, applied) = run_link_on(&crafted_target(), "rlib_rmeta", &rlib);
        assert_eq!(applied.len(), 1);
        assert_eq!(lea_target(&bin), INJECT_BASE);
    }

    /// An rlib compiled for a platform whose objects are not ELF has to be
    /// refused, even when its architecture matches the target's.
    ///
    /// A replacement crate built on Windows (or with a Windows `--target`) is
    /// COFF, and `object` reads COFF as readily as ELF: an x86-64 one passed
    /// the architecture gate, and a splice with no relocations in it was
    /// patched into the ELF target and reported as applied. Its code follows the
    /// Win64 calling convention -- arguments in `rcx`/`rdx`/`r8`/`r9` rather
    /// than `rdi`/`rsi`/`rdx`/`rcx` -- so the patched function read garbage for
    /// every argument, with nothing anywhere saying why. A splice that did have
    /// relocations was refused only as a "non-ELF relocation", which names
    /// neither the platform nor the remedy.
    #[test]
    fn test_link_rlib_refuses_a_non_elf_member() {
        use object::write::Object;
        use object::{Architecture, BinaryFormat, Endianness, SectionKind};

        // Mach-O caps a section name at 16 bytes, which is too short for a
        // range in the crafted target; the format is refused before any range
        // is read, so a short one stands in for it.
        let coff_name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20);
        for (format, platform, name) in [
            (BinaryFormat::Coff, "Windows", coff_name.as_str()),
            (BinaryFormat::MachO, "Apple", ".rspl.0.20"),
        ] {
            let mut obj = Object::new(format, Architecture::X86_64, Endianness::Little);
            let name = name.as_bytes().to_vec();
            let rspl = obj.add_section(b"__TEXT".to_vec(), name, SectionKind::Text);
            obj.append_section_data(rspl, &HELPER_CODE, 16);
            let rlib = ar_wrap("splice.o", &obj.write().unwrap());

            let msg = link_err(&format!("rlib_{format:?}"), &rlib);
            assert!(msg.contains("not ELF"), "message was {msg:?}");
            assert!(msg.contains(platform), "message was {msg:?}");
            assert!(
                msg.contains("x86_64-unknown-linux-gnu"),
                "message was {msg:?}"
            );
        }

        // A WebAssembly object, which is what a `wasm32` build puts in its
        // members. `object` is built without its wasm reader, so the member is
        // unparseable -- and used to be refused as damaged, with "Rebuild the
        // rlib" as the remedy, which rebuilds the same wasm.
        let mut wasm = Vec::from(&b"\0asm\x01\0\0\0"[..]);
        wasm.extend_from_slice(&[0u8; 64]);
        let msg = link_err("rlib_wasm", &ar_wrap("splice.o", &wasm));
        assert!(msg.contains("WebAssembly"), "message was {msg:?}");
        assert!(
            msg.contains("x86_64-unknown-linux-gnu"),
            "message was {msg:?}"
        );
        assert!(!msg.contains("Rebuild the rlib"), "message was {msg:?}");
    }

    /// An rlib with no `.rspl.*` section in any member has nothing to splice.
    /// It used to link: zero patches, a warning on stderr, and the output
    /// written as an unchanged copy of the target with exit status 0 -- which is
    /// what the wrong rlib (a helper crate's, a stale path, every `#[Splice]`
    /// `#[cfg]`-ed out) got a user, right before `./patched` ran the original.
    /// It has to be refused like every other run that would report an
    /// unpatched target as a success.
    #[test]
    fn test_link_rlib_refuses_an_rlib_without_splices() {
        use object::write::Object;
        use object::{Architecture, BinaryFormat, Endianness, SectionKind};

        // A well-formed object of the target's architecture, with code and data
        // in it -- just no splice section. Alongside the metadata member rustc
        // puts in every rlib, so the count in the message is of object members.
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text = obj.add_section(vec![], b".text.helper".to_vec(), SectionKind::Text);
        obj.append_section_data(text, &HELPER_CODE, 1);
        let rodata = obj.add_section(vec![], b".rodata.table".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(rodata, &table_data(), 1);
        let member = obj.write().unwrap();
        let mut rmeta = Vec::from(&b"rust\0\0\0\0"[..]);
        rmeta.extend_from_slice(&[0xab; 64]);
        let rlib = ar_wrap_many(&[("lib.rmeta", &rmeta), ("helper.o", &member)]);

        let msg = link_err("rlib_no_splices", &rlib);
        assert!(msg.contains("no `#[Splice]` items in"), "message was {msg:?}");
        assert!(msg.contains("1 object member(s)"), "message was {msg:?}");
        assert!(msg.contains("unchanged copy of the target"), "message was {msg:?}");
    }

    /// An rlib whose splice reads a `TABLE` through
    /// `lea rax, [rip + TABLE]`, where `TABLE` is declared at `sym_value`
    /// bytes into the 16-byte `.rodata.table` section it is defined in.
    ///
    /// rustc writes 0 there. The parameter is what a damaged or crafted symbol
    /// table can say instead: `st_value` is an offset into the section, and
    /// nothing in the archive has vetted it.
    fn build_obj_sym_value(sym_value: u64) -> Vec<u8> {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let table = table_data();
        let rodata = obj.add_section(vec![], b".rodata.table".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(rodata, &table, 1);
        let table_sym = obj.add_symbol(Symbol {
            name: b"TABLE".to_vec(),
            value: sym_value,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: WSection::Section(rodata),
            flags: SymbolFlags::None,
        });

        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, &PTR_SPLICE_CODE, 16);
        obj.add_relocation(
            rspl,
            Relocation {
                offset: 3,
                symbol: table_sym,
                addend: -4,
                flags: RelocationFlags::Elf { r_type: object::elf::R_X86_64_PC32 },
            },
        )
        .unwrap();

        obj.write().unwrap()
    }

    /// [`build_obj_sym_value`]'s object, as a one-member rlib.
    fn build_rlib_sym_value(sym_value: u64) -> Vec<u8> {
        ar_wrap("splice.o", &build_obj_sym_value(sym_value))
    }

    /// Follow the `lea rax, [rip + d32]` of [`PTR_SPLICE_CODE`] patched at file
    /// offset 0x1000 and return the address it resolves to.
    fn lea_target(bin: &Binary) -> u64 {
        let d = bin.data();
        assert_eq!((d[0x1000], d[0x1002]), (0x48, 0x05), "lea opcode");
        let disp = i32::from_le_bytes(d[0x1003..0x1007].try_into().unwrap());
        (SPLICE_VA as i64 + 7 + disp as i64) as u64
    }

    /// A symbol's `st_value` is an offset into the section it is defined in, so
    /// one that runs past the end of that section is not a definition a
    /// reference can be pointed at and has to be refused.
    ///
    /// It used to be added to the section's injected address unchecked. The
    /// reference then pointed at whatever followed the section in the injected
    /// blob -- the next section's bytes, a synthesized GOT slot -- or, for a
    /// large enough value, past the end of the injected segment at an address
    /// nothing maps at all. `resplice` reported a successful splice in every
    /// case: the 16-byte table below with `st_value = 0x10000` resolved to
    /// 0x413000, 0x10000 bytes past a segment that is 16 bytes long.
    #[test]
    fn test_link_rlib_rejects_symbol_value_outside_its_section() {
        let rlib_path = temp_path("rlib_sym_oob");
        fs::write(&rlib_path, build_rlib_sym_value(0x1_0000)).unwrap();
        let mut bin = load(&crafted_target());
        let result = link_rlib(&mut bin, &rlib_path);
        fs::remove_file(&rlib_path).ok();

        let msg = format!("{:#}", result.expect_err("expected an error"));
        assert!(msg.contains("\"TABLE\" at offset 0x10000"), "message was {msg:?}");
        assert!(msg.contains(".rodata.table"), "message was {msg:?}");
        assert!(msg.contains("only 16 bytes"), "message was {msg:?}");
        // Refused before anything was written over the target's own bytes.
        assert_eq!(&bin.data()[0x1000..0x1020], &[0xcc; 0x20], "target was patched");

        // One byte past the end is the same mistake, and just as refused: the
        // interesting values are the ones a wrong offset lands on, not only the
        // wild ones.
        let msg = link_err("rlib_sym_oob_1", &build_rlib_sym_value(17));
        assert!(msg.contains("at offset 0x11"), "message was {msg:?}");

        // The boundary itself is legal -- an end marker names the first byte
        // past the section -- and so is every offset inside it. Each has to
        // still resolve, to exactly that many bytes into the injected section.
        for value in [0, 1, 8, 16] {
            let (bin, applied) =
                run_link_on(&crafted_target(), "rlib_sym_ok", &build_rlib_sym_value(value));
            assert_eq!(applied.len(), 1);
            assert_eq!(lea_target(&bin), INJECT_BASE + value, "st_value {value}");
        }
    }

    /// A common symbol (`SHN_COMMON`) is a request for space a linker is meant
    /// to allocate, not a definition with an address: `st_value` holds the
    /// alignment it wants. `resplice` allocates no such storage, so it has to
    /// refuse the reference.
    ///
    /// It used to fall through to the "absolute symbol" arm, which takes
    /// `st_value` as the final address. `object` reports a common symbol's
    /// address as 0 precisely so the alignment is not mistaken for one, so 0 is
    /// what got written: the patched binary dereferenced a null pointer, and
    /// `resplice` reported a successful splice.
    #[test]
    fn test_link_rlib_rejects_common_symbol() {
        use object::write::{Object, Relocation, Symbol, SymbolSection as WSection};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
            SymbolKind, SymbolScope,
        };

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let counter = obj.add_symbol(Symbol {
            name: b"shared_counter".to_vec(),
            value: 8, // a common symbol's value is its alignment
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: WSection::Common,
            flags: SymbolFlags::None,
        });
        let name = format!(".rspl.{SPLICE_VA:x}.{:x}", SPLICE_VA + 0x20).into_bytes();
        let rspl = obj.add_section(vec![], name, SectionKind::Text);
        obj.append_section_data(rspl, &PTR_SPLICE_CODE, 16);
        obj.add_relocation(
            rspl,
            Relocation {
                offset: 3,
                symbol: counter,
                addend: -4,
                flags: RelocationFlags::Elf { r_type: object::elf::R_X86_64_PC32 },
            },
        )
        .unwrap();

        let msg = link_err("rlib_common", &ar_wrap("splice.o", &obj.write().unwrap()));
        assert!(msg.contains("SHN_COMMON"), "message was {msg:?}");
        assert!(msg.contains("shared_counter"), "message was {msg:?}");
        assert!(msg.contains("address 0"), "message was {msg:?}");
    }

    /// The file offset of the `Elf64_Sym` entry for the symbol named `sym`.
    fn sym_entry_off(member: &[u8], sym: &str) -> usize {
        let obj = object::File::parse(member).unwrap();
        let symtab = obj
            .sections()
            .find(|s| matches!(s.name(), Ok(".symtab")))
            .expect(".symtab");
        let (off, _) = symtab.file_range().expect("symtab file range");
        let index = obj
            .symbols()
            .find(|s| matches!(s.name(), Ok(n) if n == sym))
            .expect("symbol")
            .index()
            .0;
        off as usize + index * 24 // Elf64_Sym is 24 bytes
    }

    /// Rewrite the `st_shndx` of the symbol named `sym` in an ELF64 object,
    /// leaving everything else alone. `object::write` cannot emit the reserved
    /// indices, and a real toolchain emits `SHN_XINDEX` only for an object with
    /// more than 65279 sections.
    fn set_st_shndx(member: &mut [u8], sym: &str, shndx: u16) {
        // st_shndx sits at offset 6 of the entry, after st_name/st_info/st_other.
        let at = sym_entry_off(member, sym) + 6;
        member[at..at + 2].copy_from_slice(&shndx.to_le_bytes());
    }

    /// `SHN_ABS` is the one section index with no section behind it whose
    /// `st_value` really is the answer: a link-time constant, which means the
    /// same wherever the image lands. Refusing the other such indices must not
    /// take it with them.
    #[test]
    fn test_link_rlib_resolves_an_absolute_symbol() {
        let mut member = build_obj_sym_value(0);
        set_st_shndx(&mut member, "TABLE", object::elf::SHN_ABS.0);
        // `st_value` is the whole address now, not an offset into a section, so
        // give it one inside the target rather than the 0 the builder wrote.
        let at = sym_entry_off(&member, "TABLE") + 8; // st_value
        member[at..at + 8].copy_from_slice(&(TARGET_BASE + 0x1800).to_le_bytes());

        let (bin, applied) =
            run_link_on(&crafted_target(), "rlib_abs", &ar_wrap("splice.o", &member));
        assert_eq!(applied.len(), 1);
        assert_eq!(lea_target(&bin), TARGET_BASE + 0x1800);
    }

    /// A section index `resplice` cannot resolve to a section -- a reserved
    /// one, or an `SHN_XINDEX` whose `.symtab_shndx` table is missing -- leaves
    /// a symbol with no section to inject and an `st_value` that is still a
    /// section-relative offset. That used to reach the "absolute symbol" arm
    /// too, which wrote the offset as if it were an address.
    #[test]
    fn test_link_rlib_rejects_unresolvable_section_index() {
        for shndx in [object::elf::SHN_LORESERVE, object::elf::SHN_XINDEX.0] {
            let mut member = build_obj_sym_value(0x40);
            set_st_shndx(&mut member, "TABLE", shndx);

            let msg = link_err("rlib_bad_shndx", &ar_wrap("splice.o", &member));
            assert!(msg.contains("cannot resolve it"), "message was {msg:?}");
            assert!(msg.contains("reserved or unresolvable"), "message was {msg:?}");
            assert!(msg.contains("TABLE"), "message was {msg:?}");
            assert!(msg.contains("0x40"), "message was {msg:?}");
        }
    }

    /// Linking the same rlib twice has to produce the same bytes.
    ///
    /// The sections are collected into a `HashMap` and the injected segment is
    /// laid out in the order they come back out of it, which Rust randomizes per
    /// process. With more than one splice that put a different address on every
    /// injected helper and constant from one run to the next, so the patched
    /// binary -- the artifact a user ships, checksums or compares against a
    /// previous build -- was a different file each time it was produced.
    #[test]
    fn test_link_rlib_is_deterministic() {
        use object::write::{Object, Relocation};
        use object::{
            Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind,
        };

        // Four splices, each calling a helper of its own, so a layout that
        // follows `HashMap` order has four orderings to disagree about.
        let rlib = {
            let mut obj =
                Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
            for i in 0..4u64 {
                let begin = SPLICE_VA + i * 0x20;
                let helper = obj.add_section(
                    vec![],
                    format!(".text.helper{i}").into_bytes(),
                    SectionKind::Text,
                );
                // Distinct lengths, so a different order really does move the
                // later helpers to different addresses.
                obj.append_section_data(helper, &vec![0xc3; 1 + i as usize], 1);
                let helper_sym = obj.section_symbol(helper);

                let name = format!(".rspl.{begin:x}.{:x}", begin + 0x20).into_bytes();
                let rspl = obj.add_section(vec![], name, SectionKind::Text);
                obj.append_section_data(rspl, &[0xe8, 0, 0, 0, 0, 0xc3], 16);
                obj.add_relocation(
                    rspl,
                    Relocation {
                        offset: 1,
                        symbol: helper_sym,
                        addend: -4,
                        flags: RelocationFlags::Elf {
                            r_type: object::elf::R_X86_64_PLT32,
                        },
                    },
                )
                .unwrap();
            }
            ar_wrap("splice.o", &obj.write().unwrap())
        };

        let (first, applied) = run_link(&rlib);
        assert_eq!(applied.len(), 4);
        // Repeatedly, because the orders that disagree are drawn at random: a
        // single second run matching could be luck.
        for _ in 0..8 {
            let (again, _) = run_link(&rlib);
            assert_eq!(first.data(), again.data(), "patched binary is not reproducible");
        }
    }
}
