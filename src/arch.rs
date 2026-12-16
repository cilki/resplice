//! Architecture-specific pieces of the linker: endianness-aware integer
//! encoding, relocation application, and the small facts (GOT need, HI16/LO16
//! pairing) that the generic driver in [`crate::link`] needs to stay
//! architecture-agnostic.
//!
//! x86-64 and AArch64 are exercised end-to-end in this repository
//! (`tests/resplice.test` assembles its throwaway target for the host, so a run
//! covers whichever of the two it runs on). The ARM and MIPS encoders are
//! implemented from their ABI documents and pinned only by unit tests that
//! assert exact instruction-field encodings. MIPS in particular is spec-derived
//! and has known gaps (see [`apply_mips`]).
//!
//! 32-bit x86 is routed through [`apply_x86_64`], whose `R_X86_64_*` type
//! numbers do not mean the same things as i386's `R_386_*` (`R_386_32` and
//! `R_X86_64_64` are both type 1), so i386 objects with absolute relocations
//! are mis-linked rather than rejected.

use crate::Architecture;
use anyhow::{anyhow, bail, Result};
use object::elf::{
    R_AARCH64_ABS32, R_AARCH64_ABS64, R_AARCH64_ADD_ABS_LO12_NC, R_AARCH64_ADR_GOT_PAGE,
    R_AARCH64_ADR_PREL_LO21, R_AARCH64_ADR_PREL_PG_HI21, R_AARCH64_CALL26, R_AARCH64_CONDBR19,
    R_AARCH64_GOT_LD_PREL19, R_AARCH64_JUMP26, R_AARCH64_LD64_GOT_LO12_NC,
    R_AARCH64_LDST128_ABS_LO12_NC,
    R_AARCH64_LDST16_ABS_LO12_NC, R_AARCH64_LDST32_ABS_LO12_NC, R_AARCH64_LDST64_ABS_LO12_NC,
    R_AARCH64_LDST8_ABS_LO12_NC, R_AARCH64_LD_PREL_LO19, R_AARCH64_MOVW_PREL_G0,
    R_AARCH64_MOVW_PREL_G0_NC, R_AARCH64_MOVW_PREL_G1, R_AARCH64_MOVW_PREL_G1_NC,
    R_AARCH64_MOVW_PREL_G2, R_AARCH64_MOVW_PREL_G2_NC, R_AARCH64_MOVW_PREL_G3,
    R_AARCH64_MOVW_SABS_G0, R_AARCH64_MOVW_SABS_G1, R_AARCH64_MOVW_SABS_G2,
    R_AARCH64_MOVW_UABS_G0, R_AARCH64_MOVW_UABS_G0_NC, R_AARCH64_MOVW_UABS_G1,
    R_AARCH64_MOVW_UABS_G1_NC, R_AARCH64_MOVW_UABS_G2, R_AARCH64_MOVW_UABS_G2_NC,
    R_AARCH64_MOVW_UABS_G3, R_AARCH64_PREL32, R_AARCH64_PREL64, R_AARCH64_TSTBR14,
    R_ARM_ABS32, R_ARM_CALL, R_ARM_GOT_PREL, R_ARM_JUMP24, R_ARM_MOVT_ABS, R_ARM_MOVW_ABS_NC,
    R_ARM_PC24, R_ARM_REL32, R_ARM_THM_ABS5, R_ARM_THM_ALU_PREL_11_0, R_ARM_THM_JUMP19,
    R_ARM_THM_JUMP24, R_ARM_THM_JUMP6, R_ARM_THM_MOVT_ABS, R_ARM_THM_MOVT_PREL,
    R_ARM_THM_MOVW_ABS_NC, R_ARM_THM_MOVW_PREL_NC, R_ARM_THM_PC11, R_ARM_THM_PC12, R_ARM_THM_PC22,
    R_ARM_THM_PC8, R_ARM_THM_PC9, R_ARM_THM_XPC22, R_MIPS_26, R_MIPS_32, R_MIPS_64, R_MIPS_HI16,
    R_MIPS_LO16, R_MIPS_PC16,
    R_X86_64_32, R_X86_64_32S, R_X86_64_64, R_X86_64_GOTPCREL, R_X86_64_GOTPCRELX, R_X86_64_PC32,
    R_X86_64_PC64, R_X86_64_PLT32, R_X86_64_REX_GOTPCRELX,
};
use object::elf::RelocationType;

/// `R_MIPS_PC32` is absent from `object` 0.40's constant list.
const R_MIPS_PC32: RelocationType = RelocationType(248);

/// Byte order of a target binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

impl Endian {
    /// Read a `width`-byte (1/2/4/8) unsigned integer from `buf` at `off`.
    pub fn read_uint(self, buf: &[u8], off: usize, width: usize) -> u64 {
        let mut v = 0u64;
        match self {
            Endian::Little => {
                for i in 0..width {
                    v |= (buf[off + i] as u64) << (8 * i);
                }
            }
            Endian::Big => {
                for i in 0..width {
                    v = (v << 8) | buf[off + i] as u64;
                }
            }
        }
        v
    }

    /// Write the low `width` bytes (1/2/4/8) of `val` to `buf` at `off`.
    pub fn write_uint(self, buf: &mut [u8], off: usize, width: usize, val: u64) {
        let le = val.to_le_bytes();
        match self {
            Endian::Little => buf[off..off + width].copy_from_slice(&le[..width]),
            Endian::Big => {
                for i in 0..width {
                    buf[off + i] = le[width - 1 - i];
                }
            }
        }
    }
}

/// GOT-slot width for a target of the given pointer size.
pub fn got_slot_width(is_64: bool) -> usize {
    if is_64 {
        8
    } else {
        4
    }
}

/// Whether a relocation of this type is resolved through a synthesized GOT slot
/// holding the symbol's address (so the driver knows to allocate one).
pub fn needs_got(arch: Architecture, r_type: RelocationType) -> bool {
    match arch {
        Architecture::X86 | Architecture::X86_64 => matches!(
            r_type,
            R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX
        ),
        Architecture::Arm64 => matches!(
            r_type,
            R_AARCH64_ADR_GOT_PAGE | R_AARCH64_LD64_GOT_LO12_NC | R_AARCH64_GOT_LD_PREL19
        ),
        Architecture::Arm => r_type == R_ARM_GOT_PREL,
        // MIPS GOT relocations are $gp-relative into the target's own GOT and
        // cannot be satisfied by an injected segment (see `apply_mips`).
        Architecture::Mips | Architecture::Mips64 => false,
    }
}

/// Rewrite a GOT-style reference at `off` so it computes the symbol's address
/// PC-relatively instead of loading it from a GOT slot, returning the
/// relocation type that now fills the rewritten instruction's field. `None`
/// when the reference is not one of the forms recognised here; `buf` is left
/// untouched in that case.
///
/// These are the relaxations a static linker performs for a symbol it knows
/// cannot be preempted. The linker only asks for it once a reference has been
/// bound into the target or the injected segment, both at link-time offsets
/// that move together with the code referencing them; a symbol the target
/// reaches through a GOT slot of its own goes through that slot instead and is
/// never relaxed (see [`crate::TargetSymbols::got_slot`]). For a
/// position-independent target that is the difference between working and
/// not, because the slot `resplice` would otherwise synthesize holds an
/// absolute address that nothing relocates at load time.
///
/// - aarch64: `adrp xN, :got:sym` is already an ADRP and only its page changes
///   (`ADR_PREL_PG_HI21`); `ldr xT, [xN, :got_lo12:sym]` becomes
///   `add xT, xN, :lo12:sym` (`ADD_ABS_LO12_NC`). Every GOT reference to a
///   symbol is relaxed or the link refused, so an ADRP and its LDR never end up
///   disagreeing about which page they address. The tiny code model's single
///   `ldr xT, :got:sym` (a literal load of the slot) becomes `adr xT, sym`
///   (`ADR_PREL_LO21`), which has the same ±1MB reach.
/// - x86-64: a RIP-relative `mov reg, [rip + sym@GOTPCREL]` becomes
///   `lea reg, [rip + sym]`, and `call [rip + sym@GOTPCREL]` becomes
///   `addr32 call sym`, both `PC32`; the displacement field stays where it was
///   and keeps its addend. Only the `GOTPCRELX` types promise the instruction
///   is a relaxable one; plain `GOTPCREL` may sit under anything.
///
/// A nonzero addend on aarch64 addresses a byte past the start of the slot,
/// which has no meaning once there is no slot, so it is not relaxed.
pub fn relax_got(
    arch: Architecture,
    endian: Endian,
    r_type: RelocationType,
    a: i64,
    buf: &mut [u8],
    off: usize,
) -> Option<RelocationType> {
    match arch {
        Architecture::Arm64 => {
            if a != 0 || off.checked_add(4).is_none_or(|end| end > buf.len()) {
                return None;
            }
            let insn = endian.read_uint(buf, off, 4) as u32;
            match r_type {
                // ADRP: op=1, bits 28:24 = 10000.
                R_AARCH64_ADR_GOT_PAGE if insn & 0x9f00_0000 == 0x9000_0000 => {
                    Some(R_AARCH64_ADR_PREL_PG_HI21)
                }
                // LDR Xt, [Xn, #imm12*8] -> ADD Xt, Xn, #0 (the relocation
                // fills in the immediate).
                R_AARCH64_LD64_GOT_LO12_NC if insn & 0xffc0_0000 == 0xf940_0000 => {
                    let rn_rt = insn & 0x3ff;
                    endian.write_uint(buf, off, 4, (0x9100_0000 | rn_rt) as u64);
                    Some(R_AARCH64_ADD_ABS_LO12_NC)
                }
                // LDR Xt, literal -> ADR Xt, #0 (the relocation fills in the
                // displacement).
                R_AARCH64_GOT_LD_PREL19 if insn & 0xff00_0000 == 0x5800_0000 => {
                    endian.write_uint(buf, off, 4, (0x1000_0000 | (insn & 0x1f)) as u64);
                    Some(R_AARCH64_ADR_PREL_LO21)
                }
                _ => None,
            }
        }
        Architecture::X86_64 => {
            if !matches!(r_type, R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX)
                || off < 2
                || off.checked_add(4).is_none_or(|end| end > buf.len())
            {
                return None;
            }
            // ModRM must be RIP-relative (mod = 00, r/m = 101).
            let (op, modrm) = (buf[off - 2], buf[off - 1]);
            if modrm & 0xc7 != 0x05 {
                return None;
            }
            match (op, modrm) {
                // mov r, [rip+disp32] -> lea r, [rip+disp32]; a REX prefix,
                // if any, carries over unchanged.
                (0x8b, _) => buf[off - 2] = 0x8d,
                // call [rip+disp32] (FF /2) -> addr32 call rel32.
                (0xff, 0x15) if r_type == R_X86_64_GOTPCRELX => {
                    buf[off - 2] = 0x67;
                    buf[off - 1] = 0xe8;
                }
                _ => return None,
            }
            Some(R_X86_64_PC32)
        }
        _ => None,
    }
}

/// Whether a relocation of this type sits on a call or a jump, which needs
/// nothing of its symbol but somewhere to branch to. That is what lets one be
/// pointed at an [`import_stub`] instead of at the function itself.
///
/// Only the types an instruction that can do nothing else carries: x86-64's
/// `PC32` is also what a `lea` of a symbol's address has, so it is not one.
/// aarch64's conditional branches (`b.cond`, `cbz`, `tbz`) are: hand-written
/// assembly can tail-call an import from one as well as from a `b`.
pub fn is_branch(arch: Architecture, r_type: RelocationType) -> bool {
    match arch {
        Architecture::X86_64 => r_type == R_X86_64_PLT32,
        Architecture::Arm64 => matches!(
            r_type,
            R_AARCH64_CALL26 | R_AARCH64_JUMP26 | R_AARCH64_CONDBR19 | R_AARCH64_TSTBR14
        ),
        _ => false,
    }
}

/// Whether a 32-bit ARM relocation of this type sits on an A32 branch (`b`,
/// `bl` or `blx`), which is what has to change instruction set when its
/// symbol is a Thumb function. See [`apply_arm`].
pub fn is_arm_branch(r_type: RelocationType) -> bool {
    matches!(r_type, R_ARM_CALL | R_ARM_JUMP24 | R_ARM_PC24)
}

/// Machine code, to be placed at `stub_va`, that jumps to whatever address the
/// GOT slot at `slot` holds once the target is loaded: the body of a PLT
/// entry, for a function the target imports without having one. `None` on an
/// architecture there is no stub for.
///
/// The slot is addressed PC-relatively, so the stub is position-independent,
/// and it is encoded by the relocations a compiler would have put on the same
/// instructions, which is where its reach checks come from.
///
/// - aarch64: `adrp x16, slot; ldr x16, [x16, :lo12:slot]; br x16`. `x16` is
///   the scratch register the ABI lets a veneer overwrite between a call and
///   its callee, and a `br` through it is one a `bti c` landing pad accepts.
/// - x86-64: `jmp [rip + slot]`.
pub fn import_stub(
    arch: Architecture,
    endian: Endian,
    stub_va: u64,
    slot: u64,
) -> Result<Option<Vec<u8>>> {
    // (instruction bytes, then each field as (relocation, offset, addend))
    let (mut code, fields): (Vec<u8>, &[(RelocationType, usize, i64)]) = match arch {
        Architecture::Arm64 => {
            let mut code = vec![0u8; 12];
            for (i, insn) in [0x9000_0010u32, 0xf940_0210, 0xd61f_0200].into_iter().enumerate() {
                endian.write_uint(&mut code, i * 4, 4, insn as u64);
            }
            (
                code,
                &[(R_AARCH64_ADR_GOT_PAGE, 0, 0), (R_AARCH64_LD64_GOT_LO12_NC, 4, 0)],
            )
        }
        // The displacement is from the end of the instruction, four bytes
        // past its field.
        Architecture::X86_64 => (vec![0xff, 0x25, 0, 0, 0, 0], &[(R_X86_64_GOTPCREL, 2, -4)]),
        _ => return Ok(None),
    };
    for &(r_type, off, addend) in fields {
        let p = stub_va + off as u64;
        apply(arch, endian, r_type, &mut code, off, 0, addend, p, Some(slot), false, None)?;
    }
    Ok(Some(code))
}

/// The PLT stubs in `code` (a PLT section mapped at `addr`) that jump through
/// a GOT slot, each as `(slot, stub)`: the slot's address, and the address a
/// call to the import that slot belongs to should go to.
///
/// A PLT's stubs are not all one size. AArch64 ones are 16 bytes, but 24 when
/// the linker adds a `bti c` landing pad (every input BTI-marked, or
/// `-z force-bti`) or an `autia1716` (`-z pac-plt`); x86-64 ones built for IBT
/// live in `.plt.sec` rather than `.plt`. Reading which slot each stub loads is
/// what holds in all of them, so a caller binds an import's `JUMP_SLOT` by its
/// `r_offset` and keeps the fixed-stride formula only for a PLT this does not
/// recognise. The header's jump through the resolver's slot is reported too;
/// no `JUMP_SLOT` names that slot, so it binds nothing.
///
/// - AArch64: `adrp x16, slot; ldr x17, [x16, #:lo12:slot]`, with the stub
///   starting at a `bti c` right before the `adrp` if there is one. AArch64
///   instructions are little-endian whatever the data byte order.
/// - x86-64: `jmp *slot(%rip)` (`ff 25`) at the start of a 16-byte entry,
///   or after its `endbr64`, with or without a `bnd` prefix.
pub fn plt_stub_slots(arch: Architecture, addr: u64, code: &[u8]) -> Vec<(u64, u64)> {
    let mut found = Vec::new();
    match arch {
        Architecture::Arm64 => {
            const BTI_C: u32 = 0xd503_245f;
            let insns: Vec<u32> = code
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            for (i, pair) in insns.windows(2).enumerate() {
                let (adrp, ldr) = (pair[0], pair[1]);
                // `adrp x16` and a 64-bit `ldr x17, [x16, #imm]`.
                if adrp & 0x9f00_001f != 0x9000_0010 || ldr & 0xffc0_03ff != 0xf940_0211 {
                    continue;
                }
                let pc = addr + i as u64 * 4;
                let imm21 = (((adrp >> 5) & 0x7_ffff) << 2 | (adrp >> 29) & 3) as i64;
                let page = (pc & !0xfff).wrapping_add((((imm21 << 43) >> 43) << 12) as u64);
                let slot = page.wrapping_add(((ldr >> 10) & 0xfff) as u64 * 8);
                let bti = i > 0 && insns[i - 1] == BTI_C;
                found.push((slot, if bti { pc - 4 } else { pc }));
            }
        }
        Architecture::X86_64 => {
            const ENDBR64: [u8; 4] = [0xf3, 0x0f, 0x1e, 0xfa];
            for (i, entry) in code.chunks_exact(16).enumerate() {
                let at = match entry {
                    [0xff, 0x25, ..] => 0,
                    [e0, e1, e2, e3, 0xff, 0x25, ..] if [*e0, *e1, *e2, *e3] == ENDBR64 => 4,
                    [e0, e1, e2, e3, 0xf2, 0xff, 0x25, ..] if [*e0, *e1, *e2, *e3] == ENDBR64 => 5,
                    _ => continue,
                };
                let disp = i32::from_le_bytes(entry[at + 2..at + 6].try_into().unwrap());
                let stub = addr + i as u64 * 16;
                // The displacement is from the end of the six-byte `jmp`.
                let slot = (stub + at as u64 + 6).wrapping_add(disp as i64 as u64);
                found.push((slot, stub));
            }
        }
        _ => {}
    }
    found
}

/// Whether the field this relocation writes holds an absolute address, as
/// opposed to a displacement (or a slice of one) that a uniform shift of the
/// whole image leaves unchanged.
///
/// The distinction only matters for a position-independent target, where a
/// link-time absolute address is wrong by the load base and nothing fixes it up
/// (see [`crate::Binary::is_position_independent`]).
///
/// The low-half companions of a PC-relative high half are deliberately *not*
/// here: aarch64's `*_ABS_LO12_NC` family is named for taking the low 12 bits
/// of `S + A`, but it completes an `ADRP` that is PC-relative, and a load base
/// is page-aligned — so the bits it writes are the same wherever the image
/// lands. MIPS `R_MIPS_LO16` is listed because its partner `R_MIPS_HI16` builds
/// a genuinely absolute 32-bit address rather than a page displacement, so the
/// pair stands or falls together.
pub fn writes_absolute_address(arch: Architecture, r_type: RelocationType) -> bool {
    match arch {
        Architecture::X86 | Architecture::X86_64 => {
            matches!(r_type, R_X86_64_64 | R_X86_64_32 | R_X86_64_32S)
        }
        // A `movz`/`movk` sequence over `:abs_g*:` spells an address out 16
        // bits at a time, and is as absolute as the word it adds up to; the
        // `:prel_g*:` forms spell out a displacement.
        Architecture::Arm64 => {
            matches!(r_type, R_AARCH64_ABS64 | R_AARCH64_ABS32)
                || movw(r_type).is_some_and(|m| !m.pc_relative)
        }
        Architecture::Arm => matches!(r_type, R_ARM_ABS32 | R_ARM_MOVW_ABS_NC | R_ARM_MOVT_ABS),
        Architecture::Mips | Architecture::Mips64 => matches!(
            r_type,
            R_MIPS_32 | R_MIPS_64 | R_MIPS_26 | R_MIPS_HI16 | R_MIPS_LO16
        ),
    }
}

/// The relocation that fills one whole pointer with `S + A` and nothing else:
/// the form a `static` stores a reference or a function pointer in.
///
/// That is the one absolute reference a position-independent target can still
/// carry, because it is exactly what an `R_*_RELATIVE` dynamic relocation of
/// the target produces -- see [`crate::Binary::loader_slots`]. `None` for the
/// rest, whose relative relocations are left alone: no target of theirs has
/// been tried, and the 32-bit ones keep the addend in the word rather than in
/// the relocation.
pub fn pointer_reloc(arch: Architecture) -> Option<RelocationType> {
    match arch {
        Architecture::X86_64 => Some(R_X86_64_64),
        Architecture::Arm64 => Some(R_AARCH64_ABS64),
        _ => None,
    }
}

/// True for `R_MIPS_HI16`, whose resolved value depends on the low half from a
/// paired `R_MIPS_LO16` (only under the REL scheme, where the addend is stored
/// in the instruction rather than carried explicitly).
pub fn is_mips_hi16(arch: Architecture, r_type: RelocationType) -> bool {
    matches!(arch, Architecture::Mips | Architecture::Mips64) && r_type == R_MIPS_HI16
}

/// True for `R_MIPS_LO16`, the partner of an `R_MIPS_HI16`.
pub fn is_mips_lo16(arch: Architecture, r_type: RelocationType) -> bool {
    matches!(arch, Architecture::Mips | Architecture::Mips64) && r_type == R_MIPS_LO16
}

/// Sign-extend a 16-bit MIPS instruction immediate stored at `off` (the low
/// half-word of the 32-bit instruction) into an addend.
pub fn mips_lo16_addend(endian: Endian, buf: &[u8], off: usize) -> i64 {
    let insn = endian.read_uint(buf, off, 4) as u32;
    (insn & 0xffff) as i16 as i64
}

/// Refuse a resolved value that the relocation field about to be written cannot
/// hold.
///
/// Every narrow field below is written with a truncating cast, so a value that
/// does not fit is silently reduced to its low bits: the patched binary calls,
/// jumps to, or loads from an address that has nothing to do with the symbol it
/// was relocated against, and `resplice` reports a successful splice. Nothing
/// malformed is needed to get there -- on a 64-bit target an `--inject-base`
/// more than 2GB from the splice site puts every PC-relative reference into the
/// injected segment out of range of its field.
///
/// The aarch64 branch and ADRP encoders checked their own ranges from the
/// start; this is the same refusal for the fields that did not.
fn does_not_fit(kind: &str, value: i128, field: &str) -> anyhow::Error {
    anyhow!(
        "{kind} {} does not fit the {field} field this relocation writes; \
         truncating it would leave the reference pointing at an unrelated \
         address. {TOO_FAR}",
        signed_hex(value)
    )
}

/// What to do about a reference whose resolved value is out of its field's
/// range. Every range refusal ends with it, so the aarch64 branch and ADRP
/// fields -- by far the narrowest a splice meets, and so the ones an
/// `--inject-base` most often puts out of reach -- say so as well as the
/// 32-bit fields do.
const TOO_FAR: &str = "The symbol is too far from the relocated site -- when either \
     of them is in the injected segment, choose an --inject-base closer to the splice";

/// What to write in place of a conditional branch that cannot reach.
const BRANCH_OVER_B: &str = "the opposite test branching over a `b`, which reaches ±128MB";

/// `value` in hex with its sign, for an error message.
///
/// `{:#x}` formats a negative integer as its two's complement, so a reference
/// 2GB *behind* its site read `0xffffffff7fffff00` -- or 32 digits of it for an
/// `i128` -- and the one thing the reader needs from it, which way and how far
/// the symbol is, had to be decoded by hand.
fn signed_hex(value: i128) -> String {
    if value < 0 {
        format!("-{:#x}", value.unsigned_abs())
    } else {
        format!("{value:#x}")
    }
}

/// The immediate of a branch that counts 4-byte instructions in a signed
/// `bits`-bit field, for a byte displacement `x` from the PC it resolves
/// against.
///
/// Both conditions are checked on the full-width displacement, before it is
/// narrowed to the field: a displacement far too large to encode would
/// otherwise wrap into the permitted range and pass (16GB away on aarch64 is
/// `0x1_0000_0000` instructions, which narrows to a branch to itself), and one
/// that is not 4-byte aligned would silently round towards the branch and land
/// somewhere else.
fn branch_imm(x: i64, bits: u32, what: &str) -> Result<u32> {
    if x & 3 != 0 {
        bail!(
            "{what} displacement {} is not 4-byte aligned; the immediate counts \
             whole instructions",
            signed_hex(x.into())
        );
    }
    let reach = 1i64 << (bits + 1);
    if !(-reach..reach).contains(&x) {
        bail!(
            "{what} displacement {} is out of reach of its {bits}-bit immediate \
             (±{reach:#x} bytes). {TOO_FAR}",
            signed_hex(x.into())
        );
    }
    Ok(((x >> 2) as u32) & ((1 << bits) - 1))
}

/// Width of the field the encoder for `r_type` reads and writes at the
/// relocated offset: eight bytes for the handful of 64-bit relocations, and a
/// four-byte instruction (or word) for everything else, including the types
/// [`apply`] goes on to reject.
fn field_width(arch: Architecture, r_type: RelocationType) -> usize {
    let wide = match arch {
        Architecture::X86 | Architecture::X86_64 => matches!(r_type, R_X86_64_64 | R_X86_64_PC64),
        Architecture::Arm64 => matches!(r_type, R_AARCH64_ABS64 | R_AARCH64_PREL64),
        Architecture::Arm => false,
        Architecture::Mips | Architecture::Mips64 => r_type == R_MIPS_64,
    };
    if wide { 8 } else { 4 }
}

/// Apply one relocation, writing the resolved field into `buf` at `off`.
///
/// `buf` is the section the relocation belongs to, and nothing beyond it: the
/// field at `off` is required to lie inside it, so a malformed object cannot
/// reach past the section it is relocating.
///
/// - `s` is the resolved symbol virtual address, `a` the explicit RELA addend
///   (0 for REL — those addends live in the instruction and are recovered here),
///   `p` the virtual address of the relocated field.
/// - `got_va` is the synthesized GOT slot's address when [`needs_got`] holds.
/// - `has_implicit` marks REL relocations (ARM, MIPS o32), whose addend must be
///   read back out of the field.
/// - `pair_lo` carries the paired `R_MIPS_LO16` addend for an `R_MIPS_HI16`.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    arch: Architecture,
    endian: Endian,
    r_type: RelocationType,
    buf: &mut [u8],
    off: usize,
    s: u64,
    a: i64,
    p: u64,
    got_va: Option<u64>,
    has_implicit: bool,
    pair_lo: Option<i64>,
) -> Result<()> {
    let width = field_width(arch, r_type);
    if off.checked_add(width).is_none_or(|end| end > buf.len()) {
        bail!(
            "relocation at offset {off:#x} has a {width}-byte field that runs past the \
             end of its {}-byte section",
            buf.len()
        );
    }

    match arch {
        Architecture::X86 | Architecture::X86_64 => {
            apply_x86_64(endian, r_type, buf, off, s, a, p, got_va, arch.is_64())
        }
        Architecture::Arm64 => apply_aarch64(endian, r_type, buf, off, s, a, p, got_va),
        Architecture::Arm => apply_arm(endian, r_type, buf, off, s, p, got_va),
        Architecture::Mips | Architecture::Mips64 => {
            apply_mips(
                endian,
                r_type,
                buf,
                off,
                s,
                a,
                p,
                has_implicit,
                pair_lo,
                arch.is_64(),
            )
        }
    }
}

/// Add, to the range refusal of one of aarch64's short-reach instructions, the
/// instruction to write instead.
///
/// rustc never aims one of these at another section, so a reference through
/// one comes from hand-written assembly, and its author picks the instruction.
/// That matters because `--inject-base`, the remedy every range refusal names,
/// often cannot help here: a `tbz` reaches ±32KB, and the nearest free page of
/// a target laid out for 64K pages is further than that from most of its code.
fn short_reach(e: anyhow::Error, wider: &str) -> anyhow::Error {
    anyhow!("{e}, or reach the symbol with an instruction of longer range: {wider}")
}

fn unsupported(arch: &str, r_type: RelocationType) -> anyhow::Error {
    anyhow!("unsupported {arch} relocation type {}", r_type.0)
}

#[allow(clippy::too_many_arguments)]
fn apply_x86_64(
    endian: Endian,
    r_type: RelocationType,
    buf: &mut [u8],
    off: usize,
    s: u64,
    a: i64,
    p: u64,
    got_va: Option<u64>,
    is_64: bool,
) -> Result<()> {
    // A 32-bit field cannot hold every value a reference can take on a 64-bit
    // target, so each one is range-checked before it is written. On 32-bit x86
    // every address fits by construction and the truncation *is* the right
    // modular arithmetic (a backwards reference wraps), so checking there would
    // reject legitimate relocations.
    let pc32 = |v: i64| -> Result<u64> {
        if is_64 {
            i32::try_from(v)
                .map_err(|_| does_not_fit("PC-relative displacement", v as i128, "signed 32-bit"))?;
        }
        Ok((v as i32) as u32 as u64)
    };
    match r_type {
        R_X86_64_64 => endian.write_uint(buf, off, 8, s.wrapping_add(a as u64)),
        R_X86_64_PC64 => endian.write_uint(buf, off, 8, (s as i64 + a - p as i64) as u64),
        R_X86_64_PC32 | R_X86_64_PLT32 => {
            let v = pc32(s as i64 + a - p as i64)?;
            endian.write_uint(buf, off, 4, v)
        }
        R_X86_64_32 => {
            let v = s.wrapping_add(a as u64);
            if is_64 {
                u32::try_from(v).map_err(|_| {
                    does_not_fit("absolute address", v as i128, "unsigned 32-bit")
                })?;
            }
            endian.write_uint(buf, off, 4, v as u32 as u64)
        }
        R_X86_64_32S => {
            let v = s.wrapping_add(a as u64) as i64;
            if is_64 {
                i32::try_from(v)
                    .map_err(|_| does_not_fit("absolute address", v as i128, "signed 32-bit"))?;
            }
            endian.write_uint(buf, off, 4, v as i32 as u32 as u64)
        }
        R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX => {
            let g = got_va.ok_or_else(|| anyhow!("missing GOT slot for GOTPCREL"))?;
            let v = pc32(g as i64 + a - p as i64)?;
            endian.write_uint(buf, off, 4, v);
        }
        other => return Err(unsupported("x86-64", other)),
    }
    Ok(())
}

/// Replace the bits selected by `mask` in the 32-bit instruction at `off` with
/// `value` (already positioned), preserving the rest of the opcode.
fn patch_insn(endian: Endian, buf: &mut [u8], off: usize, mask: u32, value: u32) {
    let insn = endian.read_uint(buf, off, 4) as u32;
    let insn = (insn & !mask) | (value & mask);
    endian.write_uint(buf, off, 4, insn as u64);
}

#[allow(clippy::too_many_arguments)]
fn apply_aarch64(
    endian: Endian,
    r_type: RelocationType,
    buf: &mut [u8],
    off: usize,
    s: u64,
    a: i64,
    p: u64,
    got_va: Option<u64>,
) -> Result<()> {
    let page = |x: i64| x & !0xfff;
    // The ABI's range for both 32-bit word relocations is -2^31 <= X < 2^32:
    // the field holds either representation of a 32-bit value, and nothing
    // wider. aarch64 is always 64-bit, so unlike x86-64 this is unconditional.
    let word32 = |v: i64, kind: &str| -> Result<u64> {
        if i32::try_from(v).is_err() && u32::try_from(v).is_err() {
            return Err(does_not_fit(kind, v as i128, "32-bit"));
        }
        Ok(v as u32 as u64)
    };
    match r_type {
        R_AARCH64_ABS64 => endian.write_uint(buf, off, 8, s.wrapping_add(a as u64)),
        R_AARCH64_ABS32 => {
            let v = word32(s.wrapping_add(a as u64) as i64, "absolute address")?;
            endian.write_uint(buf, off, 4, v)
        }
        R_AARCH64_PREL64 => endian.write_uint(buf, off, 8, (s as i64 + a - p as i64) as u64),
        R_AARCH64_PREL32 => {
            let v = word32(s as i64 + a - p as i64, "PC-relative displacement")?;
            endian.write_uint(buf, off, 4, v)
        }
        R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
            let imm26 = branch_imm(s as i64 + a - p as i64, 26, "aarch64 branch")?;
            patch_insn(endian, buf, off, 0x03ff_ffff, imm26);
        }
        // The other instructions that take a label. rustc reaches another
        // section through `bl`/`b` and `adrp` only, so these come from
        // hand-written assembly -- a `naked_asm!` wrapper that tests an
        // argument and tail-calls a helper (`cbz w0, {imp}`), or takes the
        // address of a `static` with `adr` -- which the assembler leaves for
        // the linker exactly as it does a `bl`.
        //
        // b.cond, cbz, cbnz: imm19 in bits 23:5, counting instructions.
        R_AARCH64_CONDBR19 => {
            let imm19 = branch_imm(s as i64 + a - p as i64, 19, "aarch64 conditional branch")
                .map_err(|e| short_reach(e, BRANCH_OVER_B))?;
            patch_insn(endian, buf, off, 0x7ffff << 5, imm19 << 5);
        }
        // tbz, tbnz: imm14 in bits 18:5, counting instructions.
        R_AARCH64_TSTBR14 => {
            let imm14 = branch_imm(s as i64 + a - p as i64, 14, "aarch64 test-and-branch")
                .map_err(|e| short_reach(e, BRANCH_OVER_B))?;
            patch_insn(endian, buf, off, 0x3fff << 5, imm14 << 5);
        }
        // `ldr xN, sym`, the load of a PC-relative literal: the field of a
        // conditional branch, counting 4-byte words.
        R_AARCH64_LD_PREL_LO19 => {
            let imm19 = branch_imm(s as i64 + a - p as i64, 19, "aarch64 literal load")
                .map_err(|e| {
                    short_reach(e, "`adrp` and a load from `:lo12:` of it, which reach ±4GB")
                })?;
            patch_insn(endian, buf, off, 0x7ffff << 5, imm19 << 5);
        }
        // ADR: ADRP's immediate, holding the byte displacement itself rather
        // than a page count.
        R_AARCH64_ADR_PREL_LO21 => {
            let x = s as i64 + a - p as i64;
            if !(-(1 << 20)..(1 << 20)).contains(&x) {
                return Err(short_reach(
                    anyhow!(
                        "aarch64 ADR displacement {} is out of reach of its 21-bit \
                         immediate (±0x100000 bytes). {TOO_FAR}",
                        signed_hex(x.into())
                    ),
                    "`adrp` and an `add` of `:lo12:`, which reach ±4GB",
                ));
            }
            adr_imm(endian, buf, off, x);
        }
        // ADRP: page offset of (S + A) relative to the page of P.
        R_AARCH64_ADR_PREL_PG_HI21 => {
            let x = page(s as i64 + a) - page(p as i64);
            adrp(endian, buf, off, x)?;
        }
        R_AARCH64_ADD_ABS_LO12_NC => {
            let imm = ((s as i64 + a) & 0xfff) as u32;
            patch_insn(endian, buf, off, 0xfff << 10, imm << 10);
        }
        R_AARCH64_LDST8_ABS_LO12_NC
        | R_AARCH64_LDST16_ABS_LO12_NC
        | R_AARCH64_LDST32_ABS_LO12_NC
        | R_AARCH64_LDST64_ABS_LO12_NC
        | R_AARCH64_LDST128_ABS_LO12_NC => {
            let scale = match r_type {
                R_AARCH64_LDST8_ABS_LO12_NC => 0,
                R_AARCH64_LDST16_ABS_LO12_NC => 1,
                R_AARCH64_LDST32_ABS_LO12_NC => 2,
                R_AARCH64_LDST64_ABS_LO12_NC => 3,
                _ => 4,
            };
            let imm = (((s as i64 + a) & 0xfff) as u32) >> scale;
            patch_insn(endian, buf, off, 0xfff << 10, imm << 10);
        }
        // GOT: the ADRP/LDR pair addresses the synthesized slot holding S.
        R_AARCH64_ADR_GOT_PAGE => {
            let g = got_va.ok_or_else(|| anyhow!("missing GOT slot for ADR_GOT_PAGE"))?;
            let x = page(g as i64 + a) - page(p as i64);
            adrp(endian, buf, off, x)?;
        }
        R_AARCH64_LD64_GOT_LO12_NC => {
            let g = got_va.ok_or_else(|| anyhow!("missing GOT slot for LD64_GOT_LO12"))?;
            let imm = (((g as i64 + a) & 0xff8) as u32) >> 3;
            patch_insn(endian, buf, off, 0xfff << 10, imm << 10);
        }
        // The tiny code model's GOT load, `ldr xN, :got:sym`: a literal load
        // whose literal is the slot.
        R_AARCH64_GOT_LD_PREL19 => {
            let g = got_va.ok_or_else(|| anyhow!("missing GOT slot for GOT_LD_PREL19"))?;
            let imm19 = branch_imm(g as i64 + a - p as i64, 19, "aarch64 GOT literal load")
                .map_err(|e| {
                    short_reach(
                        e,
                        "`adrp` and an `ldr` of `:got_lo12:`, which reach ±4GB and \
                         are what the small code model (rustc's default, in place of \
                         `-C code-model=tiny`) emits",
                    )
                })?;
            patch_insn(endian, buf, off, 0x7ffff << 5, imm19 << 5);
        }
        other => match movw(other) {
            Some(m) => apply_movw(endian, other, m, buf, off, s, a, p)?,
            None => return Err(unsupported("aarch64", other)),
        },
    }
    Ok(())
}

/// What one of aarch64's `MOVW` relocations puts in the 16-bit immediate of a
/// `movz`, `movn` or `movk`: one 16-bit group of a value that a sequence of
/// them builds in a register, which is how assembly loads an address without a
/// literal pool or an `adrp`.
///
/// ```text
/// movz x9, #:abs_g2:sym       // bits 47:32, and the register's other bits zero
/// movk x9, #:abs_g1_nc:sym    // bits 31:16
/// movk x9, #:abs_g0_nc:sym    // bits 15:0
/// ```
///
/// rustc builds an address with `adrp`, so these come from hand-written
/// assembly (`naked_asm!`, `global_asm!`), and were refused as an unsupported
/// relocation type.
#[derive(Clone, Copy)]
struct Movw {
    /// Which group of the value the immediate holds: bits `16 * group` up.
    group: u32,
    /// Whether the value is the displacement `S + A - P` (`:prel_g*:`) rather
    /// than the address `S + A` (`:abs_g*:`).
    pc_relative: bool,
    range: MovwRange,
}

/// What the value has to fit for the sequence to have built all of it. The
/// group a check is on is the highest of its sequence, so the check is that
/// nothing is left above it.
#[derive(Clone, Copy, PartialEq)]
enum MovwRange {
    /// Unsigned, on a `movz`: every higher bit is zero.
    Unsigned,
    /// Signed, on a `movz` or `movn`: every higher bit is a copy of the sign,
    /// and the relocation picks the opcode by it -- `movz` for a value that is
    /// not negative, and `movn` (which writes the complement of its immediate
    /// and sets every other bit) with the group complemented for one that is.
    Signed,
    /// `_NC`, on the `movk` of a lower group: unchecked.
    Unchecked,
}

fn movw(r_type: RelocationType) -> Option<Movw> {
    use MovwRange::{Signed, Unchecked, Unsigned};
    let (group, pc_relative, range) = match r_type {
        R_AARCH64_MOVW_UABS_G0 => (0, false, Unsigned),
        R_AARCH64_MOVW_UABS_G0_NC => (0, false, Unchecked),
        R_AARCH64_MOVW_UABS_G1 => (1, false, Unsigned),
        R_AARCH64_MOVW_UABS_G1_NC => (1, false, Unchecked),
        R_AARCH64_MOVW_UABS_G2 => (2, false, Unsigned),
        R_AARCH64_MOVW_UABS_G2_NC => (2, false, Unchecked),
        R_AARCH64_MOVW_UABS_G3 => (3, false, Unsigned),
        R_AARCH64_MOVW_SABS_G0 => (0, false, Signed),
        R_AARCH64_MOVW_SABS_G1 => (1, false, Signed),
        R_AARCH64_MOVW_SABS_G2 => (2, false, Signed),
        R_AARCH64_MOVW_PREL_G0 => (0, true, Signed),
        R_AARCH64_MOVW_PREL_G0_NC => (0, true, Unchecked),
        R_AARCH64_MOVW_PREL_G1 => (1, true, Signed),
        R_AARCH64_MOVW_PREL_G1_NC => (1, true, Unchecked),
        R_AARCH64_MOVW_PREL_G2 => (2, true, Signed),
        R_AARCH64_MOVW_PREL_G2_NC => (2, true, Unchecked),
        R_AARCH64_MOVW_PREL_G3 => (3, true, Signed),
        _ => return None,
    };
    Some(Movw { group, pc_relative, range })
}

#[allow(clippy::too_many_arguments)]
fn apply_movw(
    endian: Endian,
    r_type: RelocationType,
    m: Movw,
    buf: &mut [u8],
    off: usize,
    s: u64,
    a: i64,
    p: u64,
) -> Result<()> {
    let x = if m.pc_relative {
        (s as i64).wrapping_add(a).wrapping_sub(p as i64)
    } else {
        s.wrapping_add(a as u64) as i64
    };
    // The groups up to and including this one hold `bits` bits between them.
    // Group 3 reaches the top of the register, so nothing can be left over.
    let bits = 16 * (m.group + 1);
    let (fits, shown) = match m.range {
        MovwRange::Unsigned => ((x as u64 as u128) >> bits == 0, x as u64 as i128),
        MovwRange::Signed => ((-(1i128 << bits)..1i128 << bits).contains(&x.into()), x.into()),
        MovwRange::Unchecked => (true, 0),
    };
    if !fits {
        let (what, op) = if m.pc_relative {
            ("PC-relative displacement", "prel")
        } else {
            ("absolute address", "abs")
        };
        bail!(
            "{what} {} does not fit in {bits} bits, which relocation type {} requires \
             of it: group {group} is the highest its `movz`/`movk` sequence loads, so \
             the bits above it would be lost. Start the sequence one group higher -- \
             `movz xN, #:{op}_g{above}:sym` -- and load this group with a `movk` and \
             the unchecked `#:{op}_g{group}_nc:sym`",
            signed_hex(shown),
            r_type.0,
            group = m.group,
            above = m.group + 1,
        );
    }

    let mut mask = 0xffff << 5;
    let mut value = 0;
    let mut v = x;
    // Bits 30:29 are the opcode: 00 `movn`, 10 `movz`, 11 `movk`. A signed
    // relocation chooses between the first two; a `movk` keeps its opcode.
    let insn = endian.read_uint(buf, off, 4) as u32;
    if m.range == MovwRange::Signed && insn & (1 << 29) == 0 {
        mask |= 1 << 30;
        if x < 0 {
            v = !x;
        } else {
            value |= 1 << 30;
        }
    }
    value |= ((v as u64 >> (16 * m.group)) as u32 & 0xffff) << 5;
    patch_insn(endian, buf, off, mask, value);
    Ok(())
}

/// Encode a page displacement `x` (a multiple of 4096) into an ADRP at `off`.
fn adrp(endian: Endian, buf: &mut [u8], off: usize, x: i64) -> Result<()> {
    if x & 0xfff != 0 {
        bail!("aarch64 ADRP displacement {} is not page-aligned", signed_hex(x.into()));
    }
    if !(-(1 << 32)..(1 << 32)).contains(&x) {
        bail!(
            "aarch64 ADRP displacement {} is out of reach of its 21-bit page immediate \
             (±0x100000000 bytes). {TOO_FAR}",
            signed_hex(x.into())
        );
    }
    adr_imm(endian, buf, off, x >> 12);
    Ok(())
}

/// Write the low 21 bits of `imm` into the immediate of the ADR or ADRP at
/// `off`, which both split it into immlo (bits 30:29) and immhi (bits 23:5).
fn adr_imm(endian: Endian, buf: &mut [u8], off: usize, imm: i64) {
    let imm = imm as u32 & 0x1f_ffff;
    let immlo = imm & 0x3;
    let immhi = (imm >> 2) & 0x7ffff;
    patch_insn(endian, buf, off, (0x3 << 29) | (0x7ffff << 5), (immlo << 29) | (immhi << 5));
}

fn apply_arm(
    endian: Endian,
    r_type: RelocationType,
    buf: &mut [u8],
    off: usize,
    s: u64,
    p: u64,
    got_va: Option<u64>,
) -> Result<()> {
    // ARM ELF uses the REL scheme: the addend is stored in the field.
    let insn = endian.read_uint(buf, off, 4) as u32;
    match r_type {
        R_ARM_ABS32 => {
            let a = insn as i32 as i64;
            endian.write_uint(buf, off, 4, (s as i64 + a) as u32 as u64);
        }
        R_ARM_REL32 => {
            let a = insn as i32 as i64;
            endian.write_uint(buf, off, 4, (s as i64 + a - p as i64) as u32 as u64);
        }
        R_ARM_CALL | R_ARM_JUMP24 | R_ARM_PC24 => {
            // `blx <label>` is the one branch with no condition field: its top
            // bits are 1111 101H, and H is bit 1 of the displacement, which a
            // Thumb callee on a 2-byte boundary needs and an A32 one never has.
            let is_blx = insn >> 25 == 0x7d;
            let mut a = (((insn & 0x00ff_ffff) << 8) as i32 >> 8) as i64 * 4; // sign-extend imm24<<2
            if is_blx {
                a |= ((insn >> 23) & 2) as i64;
            }
            // Bit 0 of a function's address is not part of the address: it
            // says the function is Thumb (T32) code, to be entered in Thumb
            // state. A32 code gets there with `blx`, which a linker turns an
            // unconditional `bl` into -- and nothing else: a `b` or a
            // conditional branch stays in A32 state and would run the Thumb
            // function's bytes as A32 instructions.
            let thumb = s & 1 != 0;
            let x = (s & !1) as i64 + a - p as i64;
            if !thumb {
                let imm24 = branch_imm(x, 24, "arm branch")?;
                // The other way round: a `blx` written against what turns out
                // to be A32 code must not switch state, so it becomes a `bl`.
                let (mask, value) =
                    if is_blx { (!0, 0xeb00_0000 | imm24) } else { (0x00ff_ffff, imm24) };
                patch_insn(endian, buf, off, mask, value);
            } else if is_blx || insn >> 24 == 0xeb {
                if x & 1 != 0 {
                    bail!(
                        "arm `blx` displacement {} to Thumb code is not 2-byte aligned",
                        signed_hex(x.into())
                    );
                }
                let imm24 = branch_imm(x & !2, 24, "arm branch")?;
                let h = (x as u32 & 2) << 23;
                patch_insn(endian, buf, off, !0, 0xfa00_0000 | h | imm24);
            } else {
                bail!(
                    "this branches to Thumb (T32) code -- the callee's address {s:#x} has \
                     bit 0 set, which marks a Thumb function -- but the instruction is {}, \
                     which stays in A32 state and would run the callee's bytes as A32 \
                     instructions. Only an unconditional `bl` can be turned into the `blx` \
                     that switches. rustc compiles a call in tail position into a `b`: \
                     call the function through a pointer instead \
                     (`core::hint::black_box(f as unsafe extern \"C\" fn(_) -> _)(x)`), \
                     which loads the address with its Thumb bit and switches on the branch",
                    if insn >> 28 == 0xe { "a `b`" } else { "a conditional branch" }
                );
            }
        }
        R_ARM_MOVW_ABS_NC | R_ARM_MOVT_ABS => {
            let a = (((insn & 0xf0000) >> 4) | (insn & 0xfff)) as i16 as i64;
            let full = s as i64 + a;
            let val = if r_type == R_ARM_MOVT_ABS {
                ((full >> 16) & 0xffff) as u32
            } else {
                (full & 0xffff) as u32
            };
            let field = ((val & 0xf000) << 4) | (val & 0x0fff);
            patch_insn(endian, buf, off, 0x000f_0fff, field);
        }
        R_ARM_GOT_PREL => {
            let g = got_va.ok_or_else(|| anyhow!("missing GOT slot for R_ARM_GOT_PREL"))?;
            let a = insn as i32 as i64;
            endian.write_uint(buf, off, 4, (g as i64 + a - p as i64) as u32 as u64);
        }
        // What only Thumb code carries. Thumb splices are refused before any
        // relocation is looked at, so this is a helper the splice reaches:
        // one marked `#[instruction_set(arm::t32)]`, or Thumb assembly.
        R_ARM_THM_ABS5
        | R_ARM_THM_PC22
        | R_ARM_THM_PC8
        | R_ARM_THM_XPC22
        | R_ARM_THM_JUMP24
        | R_ARM_THM_MOVW_ABS_NC
        | R_ARM_THM_MOVT_ABS
        | R_ARM_THM_MOVW_PREL_NC
        | R_ARM_THM_MOVT_PREL
        | R_ARM_THM_JUMP19
        | R_ARM_THM_JUMP6
        | R_ARM_THM_ALU_PREL_11_0
        | R_ARM_THM_PC12
        | R_ARM_THM_PC11
        | R_ARM_THM_PC9 => bail!(
            "unsupported arm relocation type {}: it is one only Thumb (T32) code carries, \
             so the section holding it was compiled as Thumb, and on 32-bit ARM resplice \
             resolves the A32 relocations only. Compile that code as A32: build the \
             replacement crate for an `arm*` triple rather than a `thumb*` one, and \
             leave `#[instruction_set(arm::t32)]` off what a splice reaches",
            r_type.0
        ),
        other => return Err(unsupported("arm", other)),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_mips(
    endian: Endian,
    r_type: RelocationType,
    buf: &mut [u8],
    off: usize,
    s: u64,
    a: i64,
    p: u64,
    has_implicit: bool,
    pair_lo: Option<i64>,
    is_64: bool,
) -> Result<()> {
    let insn = endian.read_uint(buf, off, 4) as u32;
    // A 32-bit field holds any mips32 address, so only a mips64 target can put
    // a value out of its reach.
    let word32 = |v: i64, kind: &str| -> Result<u64> {
        if is_64 && i32::try_from(v).is_err() && u32::try_from(v).is_err() {
            return Err(does_not_fit(kind, v as i128, "32-bit"));
        }
        Ok(v as u32 as u64)
    };
    match r_type {
        R_MIPS_32 => {
            let a = if has_implicit { insn as i64 } else { a };
            let v = word32(s as i64 + a, "absolute address")?;
            endian.write_uint(buf, off, 4, v);
        }
        R_MIPS_64 => {
            let a = if has_implicit {
                endian.read_uint(buf, off, 8) as i64
            } else {
                a
            };
            endian.write_uint(buf, off, 8, s.wrapping_add(a as u64));
        }
        R_MIPS_26 => {
            let a = if has_implicit {
                ((insn & 0x03ff_ffff) << 2) as i64
            } else {
                a
            };
            let target = (s as i64 + a) as u64;
            // `j`/`jal` encode only bits 27:2 of the target; the top bits come
            // from the delay slot's own PC, so the two have to share a 256MB
            // region and the target has to be 4-byte aligned. Truncating
            // instead jumps into whatever sits at that offset of the *calling*
            // region. `Binary::jump_bytes` refuses the same thing for the
            // trampoline it encodes by hand.
            if target & 3 != 0 {
                bail!("mips jump target {target:#x} is not 4-byte aligned");
            }
            let delay_pc = p.wrapping_add(4);
            if (delay_pc >> 28) != (target >> 28) {
                bail!(
                    "mips jump from {p:#x} to {target:#x} crosses a 256MB region \
                     boundary and cannot be encoded as `j`/`jal`"
                );
            }
            let field = ((target >> 2) as u32) & 0x03ff_ffff;
            patch_insn(endian, buf, off, 0x03ff_ffff, field);
        }
        R_MIPS_HI16 => {
            // Combine this instruction's high half with the paired LO16 low half
            // so the sign of the low half carries into the high half correctly.
            let ahi = if has_implicit {
                ((insn & 0xffff) << 16) as i64
            } else {
                a << 16
            };
            let alo = pair_lo.unwrap_or(0);
            let full = ahi + alo + s as i64;
            // A HI16/LO16 pair spans 32 bits and no more. Reaching further on
            // mips64 takes the HIGHEST/HIGHER sequence, which `apply` rejects
            // as unsupported rather than mis-encoding -- so a pair that cannot
            // express the address has to be rejected here too.
            word32(full, "absolute address")?;
            let value = ((full + 0x8000) >> 16) & 0xffff;
            patch_insn(endian, buf, off, 0xffff, value as u32);
        }
        R_MIPS_LO16 => {
            let a = if has_implicit { (insn & 0xffff) as i16 as i64 } else { a };
            let value = (s as i64 + a) & 0xffff;
            patch_insn(endian, buf, off, 0xffff, value as u32);
        }
        R_MIPS_PC16 => {
            let a = if has_implicit {
                ((insn & 0xffff) as i16 as i64) << 2
            } else {
                a
            };
            // A signed 16-bit field scaled by four: ±128KB of instructions.
            let field = branch_imm(s as i64 + a - p as i64, 16, "mips branch")?;
            patch_insn(endian, buf, off, 0xffff, field);
        }
        R_MIPS_PC32 => {
            let a = if has_implicit { insn as i64 } else { a };
            let v = word32(s as i64 + a - p as i64, "PC-relative displacement")?;
            endian.write_uint(buf, off, 4, v);
        }
        other => {
            return Err(anyhow!(
                "unsupported mips relocation type {other} (note: $gp-relative GOT \
                 relocations that bind new symbols are not supported by segment injection)"
            ))
        }
    }
    Ok(())
}

/// Render an architecture and byte order for diagnostics, used when reporting
/// that an rlib member does not match the target it is being spliced into.
pub fn describe(arch: Architecture, endian: Endian) -> String {
    let a = match arch {
        Architecture::X86 => "x86",
        Architecture::X86_64 => "x86-64",
        Architecture::Arm => "arm",
        Architecture::Arm64 => "aarch64",
        Architecture::Mips => "mips",
        Architecture::Mips64 => "mips64",
    };
    let e = match endian {
        Endian::Little => "LE",
        Endian::Big => "BE",
    };
    let c = if arch.is_64() { "64-bit" } else { "32-bit" };
    format!("{a} ({e}, {c})")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Apply one relocation to a fresh 4-byte instruction word `base` and return
    /// the resulting word (decoded in `endian`).
    #[allow(clippy::too_many_arguments)]
    fn insn(
        arch: Architecture,
        endian: Endian,
        r_type: RelocationType,
        base: u32,
        s: u64,
        a: i64,
        p: u64,
        got_va: Option<u64>,
        has_implicit: bool,
        pair_lo: Option<i64>,
    ) -> u32 {
        let mut buf = [0u8; 4];
        endian.write_uint(&mut buf, 0, 4, base as u64);
        apply(
            arch, endian, r_type, &mut buf, 0, s, a, p, got_va, has_implicit, pair_lo,
        )
        .unwrap();
        endian.read_uint(&buf, 0, 4) as u32
    }

    /// Every PLT stub shape a linker emits reports the slot it jumps through
    /// and where it starts; an entry that does not jump through a slot (an
    /// IBT `.plt`'s lazy entry, which pushes an index for the resolver)
    /// reports nothing, so its import is bound by the `.plt.sec` stub instead.
    #[test]
    fn plt_stub_slots_reads_each_stub_shape() {
        let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();

        // AArch64 `-z pac-plt` stubs, as GNU ld 2.46 lays them out at 0x7d0:
        // adrp; ldr x17; add; autia1716; br x17; nop -- 24 bytes, no `bti c`.
        let pac = words(&[
            0x9000_0110, 0xf940_0211, 0x9100_0210, 0xd503_219f, 0xd61f_0220, 0xd503_201f,
            0x9000_0110, 0xf940_0611, 0x9100_2210, 0xd503_219f, 0xd61f_0220, 0xd503_201f,
        ]);
        assert_eq!(
            plt_stub_slots(Architecture::Arm64, 0x7d0, &pac),
            [(0x2_0000, 0x7d0), (0x2_0008, 0x7e8)]
        );
        // The same with `bti c` in front: the stub starts at the landing pad.
        let bti = words(&[
            0xd503_245f, 0x9000_0110, 0xf940_0211, 0x9100_0210, 0xd61f_0220, 0xd503_201f,
            0xd503_245f, 0x9000_0110, 0xf940_0611, 0x9100_2210, 0xd61f_0220, 0xd503_201f,
        ]);
        assert_eq!(
            plt_stub_slots(Architecture::Arm64, 0x840, &bti),
            [(0x2_0000, 0x840), (0x2_0008, 0x858)]
        );

        // x86-64, each entry 16 bytes at 0x1020 and jumping through 0x4000.
        let jmp = |at: u64| ((0x4000 - (0x1020 + at + 6)) as i32).to_le_bytes();
        let entry = |head: &[u8], at: u64| {
            let mut e = head.to_vec();
            e.extend(jmp(at));
            e.resize(16, 0x90);
            e
        };
        let endbr = [0xf3, 0x0f, 0x1e, 0xfa];
        for (head, at) in [
            (vec![0xff, 0x25], 0),                       // lazy `.plt`
            ([&endbr[..], &[0xff, 0x25]].concat(), 4),       // `.plt.sec`
            ([&endbr[..], &[0xf2, 0xff, 0x25]].concat(), 5), // `.plt.sec`, `bnd jmp`
        ] {
            let code = entry(&head, at);
            assert_eq!(plt_stub_slots(Architecture::X86_64, 0x1020, &code), [(0x4000, 0x1020)]);
        }
        // An IBT `.plt` lazy entry: endbr64; push $0; bnd jmp .plt; nop.
        let lazy = [
            0xf3, 0x0f, 0x1e, 0xfa, 0x68, 0, 0, 0, 0, 0xf2, 0xe9, 0xe1, 0xff, 0xff, 0xff, 0x90,
        ];
        assert_eq!(plt_stub_slots(Architecture::X86_64, 0x1020, &lazy), []);
    }

    #[test]
    fn endian_roundtrip() {
        let mut b = [0u8; 8];
        Endian::Big.write_uint(&mut b, 0, 4, 0x1122_3344);
        assert_eq!(&b[..4], &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(Endian::Big.read_uint(&b, 0, 4), 0x1122_3344);
        Endian::Little.write_uint(&mut b, 0, 8, 0x1122_3344_5566_7788);
        assert_eq!(Endian::Little.read_uint(&b, 0, 8), 0x1122_3344_5566_7788);
    }

    /// aarch64's GOT pair relaxes to `adrp` + `add` addressing the symbol
    /// itself: `ldr x8, [x9, :got_lo12:sym]` becomes `add x8, x9, :lo12:sym`.
    #[test]
    fn aarch64_got_pair_relaxes_to_adrp_add() {
        let (a, le) = (Architecture::Arm64, Endian::Little);
        let p = 0x40_0000u64;
        let s = 0x41_2345u64;

        // adrp x8, 0 -- the instruction stays, only the relocation changes.
        let mut adrp_buf = 0x9000_0008u32.to_le_bytes();
        let t = relax_got(a, le, R_AARCH64_ADR_GOT_PAGE, 0, &mut adrp_buf, 0).unwrap();
        assert_eq!(t, R_AARCH64_ADR_PREL_PG_HI21);
        assert_eq!(u32::from_le_bytes(adrp_buf), 0x9000_0008);
        apply(a, le, t, &mut adrp_buf, 0, s, 0, p, None, false, None).unwrap();
        assert_eq!(
            u32::from_le_bytes(adrp_buf),
            insn(
                a,
                le,
                R_AARCH64_ADR_PREL_PG_HI21,
                0x9000_0008,
                s,
                0,
                p,
                None,
                false,
                None
            )
        );

        // ldr x8, [x9] -> add x8, x9, #0x345
        let mut ldr_buf = 0xf940_0128u32.to_le_bytes();
        let t = relax_got(a, le, R_AARCH64_LD64_GOT_LO12_NC, 0, &mut ldr_buf, 0).unwrap();
        assert_eq!(t, R_AARCH64_ADD_ABS_LO12_NC);
        apply(a, le, t, &mut ldr_buf, 0, s, 0, p + 4, None, false, None).unwrap();
        assert_eq!(
            u32::from_le_bytes(ldr_buf),
            0x9100_0000 | (0x345 << 10) | (9 << 5) | 8
        );

        // Not an LDR (here a 32-bit `ldr w8, [x9]`), or a nonzero addend: left
        // alone, so the caller refuses the reference instead.
        let mut w = 0xb940_0128u32.to_le_bytes();
        assert!(relax_got(a, le, R_AARCH64_LD64_GOT_LO12_NC, 0, &mut w, 0).is_none());
        assert_eq!(u32::from_le_bytes(w), 0xb940_0128);
        let mut x = 0xf940_0128u32.to_le_bytes();
        assert!(relax_got(a, le, R_AARCH64_LD64_GOT_LO12_NC, 8, &mut x, 0).is_none());
        assert_eq!(u32::from_le_bytes(x), 0xf940_0128);
    }

    /// `-C code-model=tiny` reaches every `extern` static, and the address of
    /// every `extern` function, with one `ldr xN, :got:sym`. It was refused as
    /// "unsupported aarch64 relocation type 309". Against a synthesized slot it
    /// loads the slot; relaxed, it becomes `adr xN, sym`. Each expected word is
    /// what GNU `as` assembles for the same instruction over the same distance.
    #[test]
    fn aarch64_tiny_got_load_is_encoded_and_relaxes_to_adr() {
        let (a, le) = (Architecture::Arm64, Endian::Little);
        assert!(needs_got(a, R_AARCH64_GOT_LD_PREL19));

        // ldr x1, 0x420018 -- the slot, 0x38 bytes back.
        let slot = Some(0x42_0018);
        let got = insn(a, le, R_AARCH64_GOT_LD_PREL19, 0x5800_0001, 0, 0, 0x42_0050, slot, false, None);
        assert_eq!(got, 0x58ff_fe41);
        let (mut buf, slot) = ([0u8; 4], Some(0x50_0000));
        let far = apply(a, le, R_AARCH64_GOT_LD_PREL19, &mut buf, 0, 0, 0, 0x40_0000, slot, false, None)
            .expect_err("slot out of reach")
            .to_string();
        assert!(far.contains("out of reach") && far.contains(":got_lo12:"), "{far}");

        // ldr x3, :got:sym -> adr x3, sym, aimed at the symbol itself.
        let mut ldr = 0x5800_0003u32.to_le_bytes();
        let t = relax_got(a, le, R_AARCH64_GOT_LD_PREL19, 0, &mut ldr, 0).unwrap();
        assert_eq!(t, R_AARCH64_ADR_PREL_LO21);
        assert_eq!(u32::from_le_bytes(ldr), 0x1000_0003);
        apply(a, le, t, &mut ldr, 0, 0x40_00cf, 0, 0x40_00cc, None, false, None).unwrap();
        assert_eq!(u32::from_le_bytes(ldr), 0x7000_0003);

        // A 32-bit `ldr w3, :got:sym` is not a slot load to relax.
        let mut w = 0x1800_0003u32.to_le_bytes();
        assert!(relax_got(a, le, R_AARCH64_GOT_LD_PREL19, 0, &mut w, 0).is_none());
        assert_eq!(u32::from_le_bytes(w), 0x1800_0003);
    }

    /// x86-64 relaxes the `GOTPCRELX` forms the ABI marks relaxable, and only
    /// those: `mov` to `lea`, `call [rip+got]` to `addr32 call`.
    #[test]
    fn x86_64_got_loads_and_calls_relax() {
        let (a, le) = (Architecture::X86_64, Endian::Little);

        // mov rax, [rip+0] -> lea rax, [rip+0]
        let mut mov = [0x48, 0x8b, 0x05, 0, 0, 0, 0];
        assert_eq!(
            relax_got(a, le, R_X86_64_REX_GOTPCRELX, -4, &mut mov, 3),
            Some(R_X86_64_PC32)
        );
        assert_eq!(&mov[..3], &[0x48, 0x8d, 0x05]);

        // call [rip+0] -> addr32 call rel32
        let mut call = [0xff, 0x15, 0, 0, 0, 0];
        assert_eq!(
            relax_got(a, le, R_X86_64_GOTPCRELX, -4, &mut call, 2),
            Some(R_X86_64_PC32)
        );
        assert_eq!(&call[..2], &[0x67, 0xe8]);

        // Plain GOTPCREL, a non-RIP-relative operand, and a `jmp [rip+got]`
        // are all left alone.
        let mut plain = [0x48, 0x8b, 0x05, 0, 0, 0, 0];
        assert!(relax_got(a, le, R_X86_64_GOTPCREL, -4, &mut plain, 3).is_none());
        let mut sib = [0x8b, 0x04, 0, 0, 0, 0];
        assert!(relax_got(a, le, R_X86_64_GOTPCRELX, -4, &mut sib, 2).is_none());
        let mut jmp = [0xff, 0x25, 0, 0, 0, 0];
        assert!(relax_got(a, le, R_X86_64_GOTPCRELX, -4, &mut jmp, 2).is_none());
        assert_eq!((plain[1], sib[0], jmp[0]), (0x8b, 0x8b, 0xff));
        // A field at the very start leaves no room for the opcode before it.
        assert!(relax_got(a, le, R_X86_64_GOTPCRELX, -4, &mut [0; 4], 0).is_none());
    }

    /// `buf` is the relocation's own section, so a field that does not fit
    /// inside it is an error -- never a write into the bytes that follow.
    #[test]
    fn field_outside_its_section_is_rejected() {
        let (a, le) = (Architecture::X86_64, Endian::Little);
        let mut buf = [0u8; 8];

        // An 8-byte ABS64 field needs the whole buffer; one byte in, it does not
        // fit, even though the 4-byte relocation types still would.
        let err = apply(a, le, R_X86_64_64, &mut buf, 1, 0x1234, 0, 0, None, false, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("runs past the end"), "message was {err:?}");
        assert!(buf.iter().all(|&b| b == 0), "buffer was written to");

        apply(a, le, R_X86_64_32, &mut buf, 4, 0x1234, 0, 0, None, false, None).unwrap();
        assert!(apply(a, le, R_X86_64_32, &mut buf, 5, 0x1234, 0, 0, None, false, None).is_err());
        // An offset at or past the end is rejected rather than wrapping.
        assert!(apply(a, le, R_X86_64_32, &mut buf, usize::MAX, 0, 0, 0, None, false, None).is_err());
    }

    /// A resolved value that does not fit the field being written is refused,
    /// not truncated. Writing its low bits leaves the reference pointing at an
    /// unrelated address, and nothing downstream can tell that happened.
    #[test]
    fn out_of_range_fields_are_rejected() {
        let le = Endian::Little;
        let mut buf = [0u8; 8];
        // 4GB away: the branch/load would have to reach it through a 32-bit
        // field. Reachable in practice through `--inject-base`.
        let far = 0x1_0000_0000u64;

        let err = |r_type, s, a, p, arch| {
            let mut buf = [0u8; 8];
            let e = apply(arch, le, r_type, &mut buf, 0, s, a, p, None, false, None)
                .expect_err("value does not fit its field")
                .to_string();
            assert!(buf.iter().all(|&b| b == 0), "field was written anyway");
            e
        };

        // x86-64: a call 4GB away does not fit a PC32/PLT32 displacement.
        let e = err(R_X86_64_PLT32, far, -4, 0x1000, Architecture::X86_64);
        assert!(e.contains("does not fit"), "message was {e:?}");
        assert!(e.contains("signed 32-bit"), "message was {e:?}");
        // Nor does its address fit an absolute 32-bit field, signed or not.
        err(R_X86_64_32, far, 0, 0, Architecture::X86_64);
        err(R_X86_64_32S, 0x8000_0000, 0, 0, Architecture::X86_64); // fits u32, not i32
        // In range, both still write the field.
        apply(Architecture::X86_64, le, R_X86_64_32, &mut buf, 0, 0xffff_f000, 0, 0, None, false, None)
            .unwrap();
        assert_eq!(le.read_uint(&buf, 0, 4), 0xffff_f000);

        // 32-bit x86 has no such limit: every address fits the field, and a
        // backwards reference truncating to its low 32 bits is the correct
        // modular arithmetic rather than a dropped high half.
        apply(Architecture::X86, le, R_X86_64_PC32, &mut buf, 0, 0x1000, -4, 0xf000_0000, None, false, None)
            .unwrap();
        assert_eq!(le.read_uint(&buf, 0, 4), 0x1000_0ffc);

        // aarch64's 32-bit word relocations: -2^31 <= X < 2^32.
        err(R_AARCH64_ABS32, far, 0, 0, Architecture::Arm64);
        err(R_AARCH64_PREL32, far, 0, 0, Architecture::Arm64);
        apply(Architecture::Arm64, le, R_AARCH64_ABS32, &mut buf, 0, 0xffff_f000, 0, 0, None, false, None)
            .unwrap();

        // mips `j`/`jal` encode bits 27:2 of the target, taking the rest from
        // the delay slot's own PC, so the two must share a 256MB region.
        let e = err(R_MIPS_26, 0x1000_0000, 0, 0, Architecture::Mips);
        assert!(e.contains("256MB"), "message was {e:?}");
        let e = err(R_MIPS_26, 0x0040_0102, 0, 0, Architecture::Mips);
        assert!(e.contains("4-byte aligned"), "message was {e:?}");
        // A 16-bit branch field reaches ±128KB.
        let e = err(R_MIPS_PC16, 0x0040_0000, 0, 0, Architecture::Mips);
        assert!(e.contains("out of reach"), "message was {e:?}");
        // On mips64 a 32-bit field, and a HI16/LO16 pair, still span 32 bits.
        err(R_MIPS_32, far, 0, 0, Architecture::Mips64);
        err(R_MIPS_HI16, far, 0, 0, Architecture::Mips64);
    }

    /// A reference an `--inject-base` put out of reach says what to do about it
    /// on aarch64 too, and how far away the symbol is in a form a reader can
    /// use. The narrowest fields a splice meets are aarch64's: a `bl` reaches
    /// ±128MB. Its refusal used to stop at "out of reach of its 26-bit
    /// immediate", naming no remedy, and a symbol *behind* the site printed as
    /// the two's complement of the distance: `0xffffff80000106b4` for one
    /// 0x7ffffef94c bytes back, from a real run with `--inject-base 0x7fffff0000`
    /// against a PIE whose `printf` stub is at 0x700.
    #[test]
    fn out_of_range_references_name_the_remedy_and_a_signed_distance() {
        let le = Endian::Little;
        let err = |arch, r_type, s: u64, p: u64| {
            let mut buf = [0u8; 8];
            apply(arch, le, r_type, &mut buf, 0, s, 0, p, None, false, None)
                .expect_err("out of range")
                .to_string()
        };

        let cases = [
            (Architecture::Arm64, R_AARCH64_CALL26, 0x700, 0x7f_ffff_0000, "-0x7ffffef900"),
            (Architecture::Arm64, R_AARCH64_ADR_PREL_PG_HI21, 0x7f_ffff_0000, 0x700, "0x7fffff0000"),
            (Architecture::Arm, R_ARM_CALL, 0x8000, 0x4_0000_8000, "-0x400000000"),
            (Architecture::X86_64, R_X86_64_PC32, 0x1000, 0x2_0000_1000, "-0x200000000"),
        ];
        for (arch, r_type, s, p, distance) in cases {
            let e = err(arch, r_type, s, p);
            assert!(e.contains("--inject-base"), "message was {e:?}");
            assert!(e.contains(&format!(" {distance} ")), "message was {e:?}");
            assert!(!e.contains("0xffff"), "message was {e:?}");
        }
    }

    #[test]
    fn aarch64_encodings() {
        let a = Architecture::Arm64;
        let le = Endian::Little;
        // BL: (S - P) >> 2 into imm26.
        assert_eq!(
            insn(a, le, R_AARCH64_CALL26, 0x9400_0000, 0x2000, 0, 0x1000, None, false, None),
            0x9400_0400
        );
        // ADRP: page(S) - page(P) into imm21 (immlo/immhi).
        assert_eq!(
            insn(a, le, R_AARCH64_ADR_PREL_PG_HI21, 0x9000_0000, 0x3000, 0, 0x1000, None, false, None),
            0xd000_0000
        );
        // ADD lo12: (S) & 0xfff into imm12.
        assert_eq!(
            insn(a, le, R_AARCH64_ADD_ABS_LO12_NC, 0x9100_0000, 0x3456, 0, 0, None, false, None),
            0x9111_5800
        );
        // GOT: ADRP + LD64 addressing a synthesized slot at 0x5040.
        assert_eq!(
            insn(a, le, R_AARCH64_ADR_GOT_PAGE, 0x9000_0000, 0, 0, 0x1000, Some(0x5040), false, None),
            0x9000_0020
        );
        assert_eq!(
            insn(a, le, R_AARCH64_LD64_GOT_LO12_NC, 0xf940_0000, 0, 0, 0, Some(0x5040), false, None),
            0xf940_2000
        );
        // ABS64 writes the full pointer.
        let mut buf = [0u8; 8];
        apply(a, le, R_AARCH64_ABS64, &mut buf, 0, 0x1234, 8, 0, None, false, None).unwrap();
        assert_eq!(le.read_uint(&buf, 0, 8), 0x123c);
    }

    /// The instructions hand-written assembly aims at a symbol, beyond the
    /// `bl`/`b` and `adrp` rustc itself uses: a `naked_asm!` splice that tests
    /// an argument and branches to a helper, or takes the address of a
    /// `static` with `adr`. Each was refused as "unsupported aarch64
    /// relocation type 274" (or 273, 279, 280), though any linker resolves
    /// them. Each expected word is what GNU `as` assembles for the same
    /// instruction over the same distance (`cbz w0, .-0x40`, and so on).
    #[test]
    fn aarch64_label_instructions_are_encoded() {
        let a = Architecture::Arm64;
        let le = Endian::Little;
        let cases = [
            // cbz w0, 0x420000
            (R_AARCH64_CONDBR19, 0x3400_0000, 0x42_0000, 0x42_0040, 0x34ff_fe00),
            // b.gt 0x420008
            (R_AARCH64_CONDBR19, 0x5400_000c, 0x42_0008, 0x42_0048, 0x54ff_fe0c),
            // tbnz w0, #0, 0x420010
            (R_AARCH64_TSTBR14, 0x3700_0000, 0x42_0010, 0x42_004c, 0x3707_fe20),
            // tbnz w0, #30, 0x420010 -- the bit number sits in bits 23:19,
            // directly above the immediate, and has to survive it.
            (R_AARCH64_TSTBR14, 0x37f0_0000, 0x42_0010, 0x42_004c, 0x37f7_fe20),
            // ldr x1, 0x420018
            (R_AARCH64_LD_PREL_LO19, 0x5800_0001, 0x42_0018, 0x42_0050, 0x58ff_fe41),
            // adr x0, 0x420020 -- forwards, and by a distance that is not a
            // multiple of four, so both halves of the immediate are in use.
            (R_AARCH64_ADR_PREL_LO21, 0x1000_0000, 0x42_0020, 0x40_00cc, 0x100f_faa0),
            (R_AARCH64_ADR_PREL_LO21, 0x1000_0000, 0x40_00cf, 0x40_00cc, 0x7000_0000),
        ];
        for (r_type, base, s, p, want) in cases {
            let got = insn(a, le, r_type, base, s, 0, p, None, false, None);
            assert_eq!(got, want, "relocation type {}: got {got:#010x}", r_type.0);
        }
        // The addend is part of the address, as for every RELA relocation.
        assert_eq!(
            insn(a, le, R_AARCH64_CONDBR19, 0x3400_0000, 0x42_0000, 8, 0x42_0000, None, false, None),
            0x3400_0040
        );
    }

    /// Their reach is far shorter than a `bl`'s -- ±1MB, and ±32KB for
    /// `tbz`/`tbnz` -- so the injected segment is often out of it. A reference
    /// that is gets refused at the first byte past the range rather than
    /// wrapped into it, and since the instruction was written by hand, the
    /// refusal names the one to write instead: `--inject-base` cannot bring a
    /// free page within 32KB of most code.
    #[test]
    fn aarch64_label_instructions_out_of_reach_name_a_wider_one() {
        let a = Architecture::Arm64;
        let le = Endian::Little;
        let p = 0x40_0000u64;
        let apply_at = |r_type, displacement: i64| {
            let mut buf = [0u8; 4];
            let s = p.wrapping_add_signed(displacement);
            apply(a, le, r_type, &mut buf, 0, s, 0, p, None, false, None).map_err(|e| {
                assert_eq!(buf, [0u8; 4], "field was written anyway");
                e.to_string()
            })
        };

        // (type, last displacement forwards, first one out of reach, remedy)
        let cases = [
            (R_AARCH64_CONDBR19, 0xf_fffc, 0x10_0000, "branching over a `b`"),
            (R_AARCH64_TSTBR14, 0x7ffc, 0x8000, "branching over a `b`"),
            (R_AARCH64_LD_PREL_LO19, 0xf_fffc, 0x10_0000, "`adrp` and a load"),
            (R_AARCH64_ADR_PREL_LO21, 0xf_ffff, 0x10_0000, "`adrp` and an `add`"),
        ];
        for (r_type, last, beyond, remedy) in cases {
            let t = r_type.0;
            apply_at(r_type, last).unwrap_or_else(|e| panic!("type {t} at {last:#x}: {e}"));
            // The range is asymmetric: one more step backwards than forwards.
            apply_at(r_type, -beyond).unwrap_or_else(|e| panic!("type {t} at -{beyond:#x}: {e}"));
            for d in [beyond, -beyond - 4] {
                let e = apply_at(r_type, d).expect_err("out of reach");
                assert!(e.contains("out of reach"), "type {t}: {e:?}");
                assert!(e.contains(&format!(" {} ", signed_hex(d.into()))), "type {t}: {e:?}");
                assert!(e.contains("--inject-base"), "type {t}: {e:?}");
                assert!(e.contains(remedy), "type {t}: {e:?}");
            }
        }

        // A branch or a literal load counts 4-byte units; `adr` counts bytes.
        for r_type in [R_AARCH64_CONDBR19, R_AARCH64_TSTBR14, R_AARCH64_LD_PREL_LO19] {
            let e = apply_at(r_type, 0x102).expect_err("misaligned");
            assert!(e.contains("not 4-byte aligned"), "type {}: {e:?}", r_type.0);
        }
        apply_at(R_AARCH64_ADR_PREL_LO21, 0x102).unwrap();
    }

    /// `movz`/`movk` with a relocation operator -- `movz x9, #:abs_g1:sym` --
    /// is how hand-written assembly builds an address in a register 16 bits at
    /// a time. Every one of them was "unsupported aarch64 relocation type 267".
    ///
    /// Each expected word is what GNU ld 2.46 writes for the same instruction,
    /// symbol value and address (`ld -Ttext=0x7000400000 --defsym ...`).
    #[test]
    fn aarch64_movw_relocations_are_encoded() {
        let a = Architecture::Arm64;
        let le = Endian::Little;
        // movz x9 / movk x9 / movn x9, with the shift of each group.
        let movz = |group: u32| 0xd280_0009 | group << 21;
        let movk = |group: u32| 0xf280_0009 | group << 21;
        const TEXT: u64 = 0x70_0040_0000;
        const BIG: u64 = 0xfedc_ba98_7654_3210;
        const FAR: u64 = TEXT + 0x1234_5678_9abc;
        const BACK: u64 = TEXT - 0x6f_edcb_a987;
        let neg = |v: u64| v.wrapping_neg();
        let cases = [
            // The address itself, checked on the group that leads a sequence
            // and unchecked on the `movk`s that follow it.
            (R_AARCH64_MOVW_UABS_G0, movz(0), 0x1234, 0, 0xd282_4689),
            (R_AARCH64_MOVW_UABS_G0_NC, movk(0), BIG, 0x4, 0xf286_4209),
            (R_AARCH64_MOVW_UABS_G1, movz(1), 0x89ab_cdef, 0x8, 0xd2b1_3569),
            (R_AARCH64_MOVW_UABS_G1_NC, movk(1), BIG, 0xc, 0xf2ae_ca89),
            (R_AARCH64_MOVW_UABS_G2, movz(2), 0x1234_5678_9abc, 0x10, 0xd2c2_4689),
            (R_AARCH64_MOVW_UABS_G2_NC, movk(2), BIG, 0x14, 0xf2d7_5309),
            (R_AARCH64_MOVW_UABS_G3, movz(3), BIG, 0x18, 0xd2ff_db89),
            (R_AARCH64_MOVW_UABS_G3, movk(3), BIG, 0x1c, 0xf2ff_db89),
            // Signed: a negative value turns the `movz` into a `movn` of the
            // complemented group, and a positive one a `movn` into a `movz`.
            (R_AARCH64_MOVW_SABS_G0, movz(0), neg(0x1234), 0x20, 0x9282_4669),
            (R_AARCH64_MOVW_SABS_G0, movz(0), 0x1234, 0x24, 0xd282_4689),
            (R_AARCH64_MOVW_SABS_G0, 0x9280_0009, 0x1234, 0x28, 0xd282_4689),
            // `movz w9`: the register width is not the relocation's to change.
            (R_AARCH64_MOVW_SABS_G0, 0x5280_0009, neg(0x1234), 0x2c, 0x1282_4669),
            (R_AARCH64_MOVW_SABS_G1, movz(1), neg(0x1234_5678), 0x30, 0x92a2_4689),
            (R_AARCH64_MOVW_SABS_G1, movz(1), 0x89ab_cdef, 0x34, 0xd2b1_3569),
            (R_AARCH64_MOVW_SABS_G2, movz(2), neg(0x1234_5678_9abc), 0x38, 0x92c2_4689),
            (R_AARCH64_MOVW_SABS_G2, movz(2), 0x1234_5678_9abc, 0x3c, 0xd2c2_4689),
            // The displacement from the instruction, signed the same way.
            (R_AARCH64_MOVW_PREL_G0, movz(0), TEXT + 0x4321, 0x40, 0xd288_5c29),
            (R_AARCH64_MOVW_PREL_G0, movz(0), TEXT - 0x4321, 0x44, 0x9288_6c89),
            (R_AARCH64_MOVW_PREL_G0_NC, movk(0), FAR, 0x48, 0xf293_4e89),
            (R_AARCH64_MOVW_PREL_G0_NC, movz(0), FAR, 0x4c, 0xd293_4e09),
            (R_AARCH64_MOVW_PREL_G1, movz(1), TEXT + 0x765_4321, 0x50, 0xd2a0_eca9),
            (R_AARCH64_MOVW_PREL_G1, movz(1), TEXT - 0x765_4321, 0x54, 0x92a0_eca9),
            (R_AARCH64_MOVW_PREL_G1_NC, movk(1), FAR, 0x58, 0xf2aa_cf09),
            (R_AARCH64_MOVW_PREL_G2, movz(2), FAR, 0x5c, 0xd2c2_4689),
            (R_AARCH64_MOVW_PREL_G2, movz(2), BACK, 0x60, 0x92c0_0de9),
            (R_AARCH64_MOVW_PREL_G2_NC, movk(2), FAR, 0x64, 0xf2c2_4689),
            (R_AARCH64_MOVW_PREL_G3, movz(3), FAR, 0x68, 0xd2e0_0009),
            (R_AARCH64_MOVW_PREL_G3, movz(3), BACK, 0x6c, 0x92e0_0009),
        ];
        for (r_type, base, s, at, want) in cases {
            let got = insn(a, le, r_type, base, s, 0, TEXT + at, None, false, None);
            assert_eq!(got, want, "relocation type {} at {at:#x}: got {got:#010x}", r_type.0);
        }
        // The addend is part of the value, carrying into the group above.
        assert_eq!(
            insn(a, le, R_AARCH64_MOVW_UABS_G1, movz(1), 0x89ab_cdef, 0x1_0000, TEXT, None, false, None),
            0xd2b1_3589
        );
    }

    /// The group that leads a sequence is the checked one: a value with bits
    /// above it would be loaded without them, so it is refused at the first
    /// value past the range rather than truncated. The `_NC` forms a `movk`
    /// carries, and group 3, which has nothing above it, take anything.
    #[test]
    fn aarch64_movw_value_wider_than_its_sequence_is_refused() {
        let a = Architecture::Arm64;
        let le = Endian::Little;
        let apply_to = |r_type, s: u64| {
            let mut buf = 0xd280_0009u32.to_le_bytes();
            apply(a, le, r_type, &mut buf, 0, s, 0, 0, None, false, None).map_err(|e| {
                assert_eq!(buf, 0xd280_0009u32.to_le_bytes(), "field was written anyway");
                e.to_string()
            })
        };

        // (type, bits it must fit, whether negative values are in range)
        let checked = [
            (R_AARCH64_MOVW_UABS_G0, 16, false),
            (R_AARCH64_MOVW_UABS_G1, 32, false),
            (R_AARCH64_MOVW_UABS_G2, 48, false),
            (R_AARCH64_MOVW_SABS_G0, 16, true),
            (R_AARCH64_MOVW_SABS_G1, 32, true),
            (R_AARCH64_MOVW_SABS_G2, 48, true),
            (R_AARCH64_MOVW_PREL_G0, 16, true),
            (R_AARCH64_MOVW_PREL_G1, 32, true),
            (R_AARCH64_MOVW_PREL_G2, 48, true),
        ];
        for (r_type, bits, signed) in checked {
            let t = r_type.0;
            let beyond = 1u64 << bits;
            apply_to(r_type, beyond - 1).unwrap_or_else(|e| panic!("type {t}: {e}"));
            let e = apply_to(r_type, beyond).expect_err("one past the range");
            assert!(e.contains(&format!("{beyond:#x} does not fit in {bits} bits")), "type {t}: {e:?}");
            let group = bits / 16 - 1;
            let op = if r_type.0 >= R_AARCH64_MOVW_PREL_G0.0 { "prel" } else { "abs" };
            assert!(e.contains(&format!("#:{op}_g{}:sym", group + 1)), "type {t}: {e:?}");
            assert!(e.contains(&format!("#:{op}_g{group}_nc:sym")), "type {t}: {e:?}");
            // An absolute address is not out of reach of anything, so
            // `--inject-base` is not the remedy.
            assert!(!e.contains("--inject-base"), "type {t}: {e:?}");

            // Below zero the signed forms reach as far again, one step
            // further; the unsigned ones not at all.
            let lowest = beyond.wrapping_neg();
            assert_eq!(apply_to(r_type, lowest).is_ok(), signed, "type {t} at -{beyond:#x}");
            let e = apply_to(r_type, lowest - 1).expect_err("one below the range");
            if signed {
                assert!(e.contains(&format!("-{:#x} does not fit", beyond + 1)), "type {t}: {e:?}");
            }
        }

        for r_type in [
            R_AARCH64_MOVW_UABS_G0_NC,
            R_AARCH64_MOVW_UABS_G1_NC,
            R_AARCH64_MOVW_UABS_G2_NC,
            R_AARCH64_MOVW_UABS_G3,
            R_AARCH64_MOVW_PREL_G0_NC,
            R_AARCH64_MOVW_PREL_G1_NC,
            R_AARCH64_MOVW_PREL_G2_NC,
            R_AARCH64_MOVW_PREL_G3,
        ] {
            for s in [u64::MAX, 1 << 63, 0x1_0000_0000_0000] {
                apply_to(r_type, s).unwrap_or_else(|e| panic!("type {}: {e}", r_type.0));
            }
        }
    }

    #[test]
    fn arm_encodings() {
        let a = Architecture::Arm;
        let le = Endian::Little;
        // BL uses the REL scheme: addend read from the (zero) branch field.
        assert_eq!(
            insn(a, le, R_ARM_CALL, 0xeb00_0000, 0x2000, 0, 0x1000, None, true, None),
            0xeb00_0400
        );
        assert_eq!(
            insn(a, le, R_ARM_MOVW_ABS_NC, 0xe300_0000, 0x1234, 0, 0, None, true, None),
            0xe301_0234
        );
        assert_eq!(
            insn(a, le, R_ARM_MOVT_ABS, 0xe340_0000, 0x1234_5678, 0, 0, None, true, None),
            0xe341_0234
        );
    }

    /// A32 code enters a Thumb function with `blx`, and a linker is what puts
    /// it there: the compiler writes `bl` against a symbol whose address has
    /// bit 0 set. Resolved as a plain `bl` that was "displacement 0x131 is not
    /// 4-byte aligned", about a call to a function the target defines.
    #[test]
    fn arm_call_to_thumb_code_becomes_blx() {
        let a = Architecture::Arm;
        let le = Endian::Little;
        // `bl` with the -8 a REL object keeps in its field.
        const BL: u32 = 0xebff_fffe;
        let call = |base, s| insn(a, le, R_ARM_CALL, base, s, 0, 0x1000, None, true, None);
        // A32 callee: still a `bl`.
        assert_eq!(call(BL, 0x2000), 0xeb00_03fe);
        // Thumb callee on a 4-byte boundary, and one 2 bytes past it, which
        // only `blx`'s H bit (bit 24) can express.
        assert_eq!(call(BL, 0x2001), 0xfa00_03fe);
        assert_eq!(call(BL, 0x2003), 0xfb00_03fe);
        // Backwards, across the sign of the immediate.
        assert_eq!(call(BL, 0x0803), 0xfbff_fdfe);
        // A `blx` written against an A32 function must not switch state, and
        // one written with H set carries it as part of its addend.
        assert_eq!(call(0xfaff_fffe, 0x2000), 0xeb00_03fe);
        assert_eq!(call(0xfbff_fffe, 0x2001), 0xfb00_03fe);

        // Nothing but an unconditional `bl` can switch: a tail call's `b`, a
        // conditional `bl` and a call out of reach are refused, not encoded.
        let err = |r_type, base: u32, s| {
            let mut buf = base.to_le_bytes();
            let e = apply(a, le, r_type, &mut buf, 0, s, 0, 0x1000, None, true, None).unwrap_err();
            assert_eq!(buf, base.to_le_bytes(), "a refused relocation wrote its field");
            format!("{e:#}")
        };
        let msg = err(R_ARM_JUMP24, 0xeaff_fffe, 0x2001);
        assert!(msg.contains("Thumb") && msg.contains("is a `b`"), "{msg}");
        assert!(msg.contains("0x2001"), "{msg}");
        let msg = err(R_ARM_JUMP24, 0x1bff_fffe, 0x2001);
        assert!(msg.contains("a conditional branch"), "{msg}");
        // An older assembler's `R_ARM_PC24` is on `bl` and `b` alike, and it
        // is the instruction that decides.
        assert_eq!(insn(a, le, R_ARM_PC24, BL, 0x2001, 0, 0x1000, None, true, None), 0xfa00_03fe);
        assert!(err(R_ARM_PC24, 0xeaff_fffe, 0x2001).contains("is a `b`"));
        let msg = err(R_ARM_CALL, BL, 0x0400_2001);
        assert!(msg.contains("out of reach"), "{msg}");
    }

    /// A Thumb relocation is named as one, with what to do about the code
    /// carrying it, rather than by number alone.
    #[test]
    fn arm_thumb_relocations_are_refused_as_thumb() {
        let err = |r_type| {
            let (a, le) = (Architecture::Arm, Endian::Little);
            let e = apply(a, le, r_type, &mut [0u8; 4], 0, 0x2000, 0, 0x1000, None, true, None);
            format!("{:#}", e.unwrap_err())
        };
        for r_type in [R_ARM_THM_PC22, R_ARM_THM_JUMP24, R_ARM_THM_MOVW_ABS_NC, R_ARM_THM_MOVT_ABS] {
            let msg = err(r_type);
            assert!(msg.contains(&format!("relocation type {}", r_type.0)), "{msg}");
            assert!(msg.contains("Thumb (T32)") && msg.contains("`arm*` triple"), "{msg}");
        }
        // Anything else unknown stays the plain refusal.
        assert_eq!(err(RelocationType(200)), "unsupported arm relocation type 200");
    }

    #[test]
    fn mips_encodings() {
        let a = Architecture::Mips;
        let be = Endian::Big;
        // JAL: (S) >> 2 into the 26-bit region field.
        assert_eq!(
            insn(a, be, R_MIPS_26, 0x0c00_0000, 0x0040_0128, 0, 0, None, true, None),
            0x0c10_004a
        );
        // HI16 carries the sign of the paired LO16 low half (here 0).
        assert_eq!(
            insn(a, be, R_MIPS_HI16, 0x3c01_0000, 0x0041_8000, 0, 0, None, true, Some(0)),
            0x3c01_0042
        );
        assert_eq!(
            insn(a, be, R_MIPS_LO16, 0x8c22_0000, 0x0041_8000, 0, 0, None, true, None),
            0x8c22_8000
        );
        assert_eq!(
            insn(a, be, R_MIPS_PC16, 0x1000_0000, 0x0040_0100, 0, 0x0040_0000, None, true, None),
            0x1000_0040
        );
        // Little-endian MIPS encodes the same instruction word in LE byte order.
        let mut buf = [0u8; 4];
        Endian::Little.write_uint(&mut buf, 0, 4, 0x0c00_0000);
        apply(a, Endian::Little, R_MIPS_26, &mut buf, 0, 0x0040_0128, 0, 0, None, true, None).unwrap();
        assert_eq!(buf, 0x0c10_004au32.to_le_bytes());
    }

    #[test]
    fn mips_got_relocs_are_rejected() {
        let mut buf = [0u8; 4];
        let err = apply(
            Architecture::Mips,
            Endian::Big,
            object::elf::R_MIPS_GOT16,
            &mut buf,
            0,
            0x1000,
            0,
            0,
            None,
            true,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("mips relocation"));
        assert!(!needs_got(Architecture::Mips, object::elf::R_MIPS_GOT16));
    }

    /// Which relocations hold an absolute address decides which references
    /// `link_objects` can resolve against a position-independent target, so the
    /// split has to follow what the encoders above actually write.
    ///
    /// The near-misses are the point: an aarch64 `*_ABS_LO12_NC` is named for
    /// an absolute address but writes only the low 12 bits of one, and it
    /// completes a PC-relative `ADRP` -- a page-aligned load base leaves both
    /// halves correct. Classifying it as absolute would refuse the form every
    /// Rust data reference compiles into on aarch64.
    #[test]
    fn absolute_and_pc_relative_relocations_are_told_apart() {
        use Architecture::{Arm, Arm64, Mips, Mips64, X86, X86_64};

        for (arch, absolute, relative) in [
            (
                X86_64,
                &[R_X86_64_64, R_X86_64_32, R_X86_64_32S][..],
                &[R_X86_64_PC64, R_X86_64_PC32, R_X86_64_PLT32, R_X86_64_GOTPCREL][..],
            ),
            (
                Arm64,
                &[
                    R_AARCH64_ABS64,
                    R_AARCH64_ABS32,
                    R_AARCH64_MOVW_UABS_G0,
                    R_AARCH64_MOVW_UABS_G1_NC,
                    R_AARCH64_MOVW_UABS_G3,
                    R_AARCH64_MOVW_SABS_G2,
                ][..],
                &[
                    R_AARCH64_MOVW_PREL_G0,
                    R_AARCH64_MOVW_PREL_G2_NC,
                    R_AARCH64_MOVW_PREL_G3,
                    R_AARCH64_PREL64,
                    R_AARCH64_PREL32,
                    R_AARCH64_CALL26,
                    R_AARCH64_JUMP26,
                    R_AARCH64_ADR_PREL_PG_HI21,
                    R_AARCH64_ADD_ABS_LO12_NC,
                    R_AARCH64_LDST8_ABS_LO12_NC,
                    R_AARCH64_LDST32_ABS_LO12_NC,
                    R_AARCH64_LDST64_ABS_LO12_NC,
                    R_AARCH64_LDST128_ABS_LO12_NC,
                    R_AARCH64_ADR_GOT_PAGE,
                    R_AARCH64_LD64_GOT_LO12_NC,
                ][..],
            ),
            (
                Arm,
                &[R_ARM_ABS32, R_ARM_MOVW_ABS_NC, R_ARM_MOVT_ABS][..],
                &[R_ARM_REL32, R_ARM_CALL, R_ARM_JUMP24, R_ARM_GOT_PREL][..],
            ),
            (
                Mips64,
                &[R_MIPS_32, R_MIPS_64, R_MIPS_26, R_MIPS_HI16, R_MIPS_LO16][..],
                &[R_MIPS_PC16, R_MIPS_PC32][..],
            ),
        ] {
            for &r in absolute {
                assert!(
                    writes_absolute_address(arch, r),
                    "{arch:?} relocation {} should be absolute",
                    r.0
                );
            }
            for &r in relative {
                assert!(
                    !writes_absolute_address(arch, r),
                    "{arch:?} relocation {} should not be absolute",
                    r.0
                );
            }
        }

        // The 32-bit variants answer exactly as their 64-bit siblings do, which
        // is how [`apply`] dispatches them: same encoders, same classification.
        for r in [R_X86_64_64, R_X86_64_32, R_X86_64_32S, R_X86_64_PC32] {
            assert_eq!(
                writes_absolute_address(X86, r),
                writes_absolute_address(X86_64, r),
                "relocation {} classified differently for x86 and x86-64",
                r.0
            );
        }
        for r in [R_MIPS_32, R_MIPS_HI16, R_MIPS_LO16, R_MIPS_PC16] {
            assert_eq!(
                writes_absolute_address(Mips, r),
                writes_absolute_address(Mips64, r),
                "relocation {} classified differently for mips and mips64",
                r.0
            );
        }
    }
}
