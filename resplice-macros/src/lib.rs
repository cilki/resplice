use proc_macro::TokenStream;
use quote::{quote, quote_spanned};
use syn::{parse_macro_input, Expr, Item, Lit, Meta};

/// Marks a function or static as a replacement for a section of the binary.
///
/// The item's machine code (or, for a `static`, its bytes) is emitted into a
/// dedicated section named `.rspl.<begin>.<end>` (addresses in lowercase hex).
/// The `resplice` tool reads this section back out of the compiled rlib, using
/// the section name to recover the target address range and the section's
/// bytes as the replacement code.
///
/// # Arguments
///
/// Both are **virtual addresses** in the target image, and the range is
/// half-open: `[begin, end)`.
///
/// * `begin` - Address of the first byte to replace
/// * `end` - Address just past the last byte to replace
///
/// # Example
///
/// The function is exported (`pub`) and given the C ABI (`extern "C"`) so the
/// replacement matches the calling convention the target's caller expects. Both
/// are added automatically when absent, so the annotated function can be written
/// as a plain `fn`; an explicitly written visibility or ABI is left untouched.
/// Any other attribute on the item is kept as written.
///
/// Replacing a function whose last instruction is a four-byte `ret` at `0x1680`
/// means an `end` of `0x1684`, not `0x1680`:
///
/// ```ignore
/// #[Splice(begin = 0x1670, end = 0x1684)]
/// fn add_one_plus_one() -> i32 {
///     1 + 1
/// }
/// ```
///
/// A `static` works the same way, replacing a data range byte-for-byte with
/// the static's initializer (its type should be `repr(C)` so the layout is
/// exact). It is exported like a function is, so the bytes survive as a
/// distinct section in the rlib:
///
/// ```ignore
/// #[Splice(begin = 0x2ec70, end = 0x2ec78)]
/// static PRICES: [u32; 2] = [100, 200];
/// ```
#[proc_macro_attribute]
#[allow(non_snake_case)]
pub fn Splice(args: TokenStream, input: TokenStream) -> TokenStream {
    let item = parse_macro_input!(input as Item);

    let meta_list = parse_macro_input!(args with syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated);

    // The range is encoded into the section name and recovered by the tool,
    // which relies on `end - begin` as the length of the region being replaced.
    // A missing or reversed range has to be refused here, where the diagnostic
    // can point at the attribute that got it wrong.
    let range = match parse_range(meta_list) {
        Ok(range) => range,
        Err(e) => return e.to_compile_error().into(),
    };
    let (begin, end) = match range {
        (Some(begin), Some(end)) if begin < end => (begin, end),
        (None, _) => return range_error(&item, "#[Splice] requires a `begin` address"),
        (_, None) => return range_error(&item, "#[Splice] requires an `end` address"),
        (Some(begin), Some(end)) => {
            return range_error(
                &item,
                &format!(
                    "#[Splice] range {begin:#x}..{end:#x} is empty or reversed: `end` is \
                     the address just past the last byte being replaced, so it must be \
                     greater than `begin`"
                ),
            )
        }
    };

    let section = format!(".rspl.{:x}.{:x}", begin, end);

    let expanded = match item {
        // Export the function and give it the C ABI unless the author already
        // specified them, so the spliced code matches the target's calling
        // convention and is emitted as an external symbol.
        Item::Fn(mut input_fn) => {
            if let Err(e) = check_signature(&input_fn.sig) {
                return e.to_compile_error().into();
            }
            // What the macro adds is spanned on the author's `fn`, not on the
            // macro. rustc keeps quiet about an item that starts with a token
            // from an external macro, and one of the lints it then dropped was
            // `no_mangle_generic_items`. The macro sees only the function and
            // not the `impl<T>` around it, so a splice written as a method of a
            // generic type is generic in a way `check_signature` cannot catch.
            // rustc emits no code for it, the rlib had no section for it, and
            // `resplice` reported the other splices as applied without a word
            // about the missing one. Denying the lint makes that a compile
            // error, and the author's span is what lets rustc report it.
            let span = input_fn.sig.fn_token.span;
            if matches!(input_fn.vis, syn::Visibility::Inherited) {
                input_fn.vis = syn::parse_quote_spanned!(span=> pub);
            }
            if input_fn.sig.abi.is_none() {
                input_fn.sig.abi = Some(syn::parse_quote_spanned!(span=> extern "C"));
            }

            // The function's own attributes are kept, like a `static`'s are.
            // Rebuilding it from its visibility, signature and body alone used
            // to drop every one of them without a word: `#[unsafe(naked)]`
            // failed to compile ("`naked_asm!` can only be used in functions
            // marked with `#[unsafe(naked)]`"), while `#[instruction_set]`,
            // `#[target_feature]`, `#[inline(never)]` and doc comments
            // compiled to a function without them.
            let export = match export_attrs(&input_fn.attrs, &section, span) {
                Ok(export) => export,
                Err(e) => return e.to_compile_error().into(),
            };
            quote_spanned! {span=>
                #export
                #[deny(no_mangle_generic_items)]
                #input_fn
            }
        }
        // A static is exported the same way so its initializer bytes land in
        // the splice section as an external symbol the linker keeps.
        Item::Static(mut input_static) => {
            if matches!(input_static.vis, syn::Visibility::Inherited) {
                input_static.vis = syn::parse_quote!(pub);
            }
            let span = input_static.static_token.span;
            let export = match export_attrs(&input_static.attrs, &section, span) {
                Ok(export) => export,
                Err(e) => return e.to_compile_error().into(),
            };
            quote! {
                #export
                #input_static
            }
        }
        other => {
            return syn::Error::new_spanned(
                other,
                "#[Splice] supports only `fn` and `static` items",
            )
            .to_compile_error()
            .into();
        }
    };

    TokenStream::from(expanded)
}

/// Refuse a function signature whose compiled code would not be the body the
/// author wrote, spanned on the part of the signature at fault.
fn check_signature(sig: &syn::Signature) -> syn::Result<()> {
    // An `async fn` compiles to a function that builds the future and returns
    // it without running a line of the body; the body only runs when something
    // polls that future. The target's caller expects the result, not a future,
    // so it got whatever the future's bytes happened to be -- `async fn f() ->
    // i32 { 1 }` compiles to `mov x0, xzr; ret` on aarch64 -- and the splice
    // applied without complaint. rustc only warns that the return type is not
    // FFI-safe.
    if let Some(asyncness) = sig.asyncness {
        return Err(syn::Error::new_spanned(
            asyncness,
            "#[Splice] cannot apply to an `async fn`: calling one only builds a future \
             and returns it, without running the body, so the target's caller would get \
             the future's bytes instead of the result. Remove `async`",
        ));
    }
    // A function generic over types or consts is not code until it is
    // instantiated, and `#[no_mangle]` cannot name an instantiation: rustc
    // emits nothing for it, so the splice used to vanish from the rlib with no
    // diagnostic at all, leaving the tool to report "no splices found".
    // Lifetime parameters are erased and are fine.
    if let Some(param) = sig
        .generics
        .params
        .iter()
        .find(|p| !matches!(p, syn::GenericParam::Lifetime(_)))
    {
        return Err(syn::Error::new_spanned(
            param,
            "#[Splice] cannot apply to a function generic over types or consts: \
             rustc emits no code for it until it is instantiated, so there would be \
             nothing to splice. Write the replacement for the concrete types the \
             target uses",
        ));
    }
    // `impl Trait` in argument position is the same thing spelled without a
    // `<T>`: each one is an anonymous type parameter, so the function is just
    // as generic and vanished from the rlib just as silently.
    if let Some(ty) = arg_position_impl_trait(sig) {
        return Err(syn::Error::new_spanned(
            ty,
            "#[Splice] cannot apply to a function taking `impl Trait`: each one is \
             an anonymous type parameter, so the function is generic and rustc emits \
             no code for it until it is instantiated. Write the replacement for the \
             concrete types the target uses",
        ));
    }
    Ok(())
}

/// The first `impl Trait` among `sig`'s argument types, however deeply nested
/// (`&impl Copy`, `Option<impl Fn()>`, ...).
///
/// Expressions are not entered: an `impl Trait` inside an array length or a
/// const argument belongs to whatever item that expression defines, not to the
/// signature.
fn arg_position_impl_trait(sig: &syn::Signature) -> Option<&syn::TypeImplTrait> {
    use syn::visit::Visit;

    struct Find<'a>(Option<&'a syn::TypeImplTrait>);
    impl<'a> Visit<'a> for Find<'a> {
        fn visit_type_impl_trait(&mut self, ty: &'a syn::TypeImplTrait) {
            self.0.get_or_insert(ty);
        }
        fn visit_expr(&mut self, _: &'a Expr) {}
    }

    let mut find = Find(None);
    for input in &sig.inputs {
        if let syn::FnArg::Typed(arg) = input {
            find.visit_type(&arg.ty);
        }
    }
    find.0
}

/// The attributes that export a spliced item into its `.rspl` section, given
/// the attributes the author already wrote on it.
///
/// `#[no_mangle]` is added only when the author has not written it. Adding it a
/// second time made rustc warn "unused attribute" on the author's own line and
/// suggest deleting it -- an error under `#![deny(warnings)]` -- for an item
/// written exactly the way the README writes its `memcpy`.
///
/// A `#[link_section]` of the author's is refused. The tool finds a splice by
/// its section name, so the item cannot live anywhere else; rustc kept the
/// macro's section and dropped the author's without a word.
///
/// Both are spanned on `span`, the author's `fn` or `static` token, so that
/// rustc reports what it finds wrong with them, as it does for attributes the
/// author wrote, instead of discarding it as an external macro's problem.
fn export_attrs(
    attrs: &[syn::Attribute],
    section: &str,
    span: proc_macro2::Span,
) -> syn::Result<proc_macro2::TokenStream> {
    let mut no_mangle = Some(quote_spanned!(span=> #[unsafe(no_mangle)]));
    for attr in attrs {
        let meta = unwrap_unsafe(&attr.meta);
        if meta.path().is_ident("no_mangle") {
            no_mangle = None;
        } else if meta.path().is_ident("link_section") {
            return Err(syn::Error::new_spanned(
                attr,
                format!(
                    "#[Splice] places this item in section `{section}`, which is how \
                     `resplice` finds it and its target range, so it cannot also have a \
                     `link_section` of its own. Remove this attribute"
                ),
            ));
        }
    }
    Ok(quote_spanned! {span=>
        #no_mangle
        #[unsafe(link_section = #section)]
    })
}

/// The meta inside `unsafe(..)`, as edition 2024 spells `no_mangle` and
/// `link_section`; any other meta as it is.
fn unwrap_unsafe(meta: &Meta) -> Meta {
    if let Meta::List(list) = meta
        && list.path.is_ident("unsafe")
        && let Ok(inner) = list.parse_args::<Meta>()
    {
        return inner;
    }
    meta.clone()
}

/// A compile error about the `#[Splice]` range, spanned on the annotated item.
fn range_error(item: &Item, message: &str) -> TokenStream {
    syn::Error::new_spanned(item, message)
        .to_compile_error()
        .into()
}

/// Extract the `begin`/`end` integer addresses from a `#[Splice(..)]` argument
/// list. Either may be missing (reported to the caller as `None`).
///
/// Anything else in the list is an error spanned on the token at fault, not
/// skipped. The address is the whole of what the macro is told, and every
/// argument it used to pass over was a range the author meant and did not get.
/// An unknown key or a non-literal value came out as "requires a `begin`
/// address". A repeated key silently took its last value. A suffix was
/// dropped, and Rust lexes `0X1000`, which has no `0X` prefix, as the literal
/// `0` with suffix `X1000`, so that splice was aimed at address 0.
fn parse_range(
    meta_list: impl IntoIterator<Item = Meta>,
) -> syn::Result<(Option<u64>, Option<u64>)> {
    let mut begin = None;
    let mut end = None;
    for meta in meta_list {
        let Meta::NameValue(nv) = meta else {
            return Err(syn::Error::new_spanned(
                meta,
                "expected `begin = <address>` or `end = <address>`",
            ));
        };
        let key = nv.path.get_ident().map(|i| i.to_string());
        let slot = match key.as_deref() {
            Some("begin") => &mut begin,
            Some("end") => &mut end,
            _ => {
                return Err(syn::Error::new_spanned(
                    &nv.path,
                    "unknown #[Splice] argument; expected `begin` or `end`",
                ));
            }
        };
        let key = key.unwrap();
        if slot.is_some() {
            return Err(syn::Error::new_spanned(
                &nv.path,
                format!("`{key}` is given more than once"),
            ));
        }
        let Expr::Lit(syn::ExprLit {
            lit: Lit::Int(lit_int),
            ..
        }) = &nv.value
        else {
            return Err(syn::Error::new_spanned(
                &nv.value,
                format!("`{key}` must be an integer literal address, like `0x1000`"),
            ));
        };
        match lit_int.suffix() {
            "" | "u64" | "usize" => {}
            s if lit_int.base10_digits() == "0" && s.starts_with(['X', 'B', 'O']) => {
                return Err(syn::Error::new_spanned(
                    lit_int,
                    format!(
                        "`0{s}` is the literal `0` with suffix `{s}`, not an address: \
                         Rust's radix prefixes are lowercase -- write `0{}`",
                        s.to_ascii_lowercase()
                    ),
                ));
            }
            s => {
                return Err(syn::Error::new_spanned(
                    lit_int,
                    format!("unexpected suffix `{s}` on `{key}`; an address takes no suffix"),
                ));
            }
        }
        *slot = Some(lit_int.base10_parse::<u64>()?);
    }
    Ok((begin, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::parse_quote;
    use syn::punctuated::Punctuated;

    fn parse(input: Punctuated<Meta, syn::Token![,]>) -> (Option<u64>, Option<u64>) {
        parse_range(input).unwrap()
    }

    /// The message `parse_range` refuses `input` with.
    fn refusal(input: Punctuated<Meta, syn::Token![,]>) -> String {
        parse_range(input).unwrap_err().to_string()
    }

    #[test]
    fn parses_begin_and_end() {
        assert_eq!(
            parse(parse_quote!(begin = 0x1000, end = 0x2000)),
            (Some(0x1000), Some(0x2000))
        );
        assert_eq!(
            parse(parse_quote!(end = 0x40_2000u64, begin = 4096usize)),
            (Some(0x1000), Some(0x40_2000))
        );
    }

    /// An argument-position `impl Trait` makes the function generic, wherever
    /// in the argument's type it appears; a return-position one does not.
    #[test]
    fn finds_impl_trait_in_argument_types_only() {
        let found = |sig: syn::Signature| arg_position_impl_trait(&sig).is_some();
        assert!(found(parse_quote!(fn f(x: impl Copy) -> i32)));
        assert!(found(parse_quote!(fn f(a: i32, x: &[Option<impl Fn()>]))));
        assert!(!found(parse_quote!(fn f(x: &i32, y: *const u8) -> i32)));
        assert!(!found(parse_quote!(fn f() -> impl Copy)));
        assert!(!found(
            parse_quote!(fn f(x: [u8; { fn g(_: impl Copy) {} 4 }]))
        ));
    }

    /// An `async fn` compiles to code that returns a future without running
    /// the body, and a generic one to no code at all; qualifiers and lifetimes
    /// that do not change what the code is are accepted.
    #[test]
    fn signatures_whose_code_is_not_the_body_are_refused() {
        let refused = |sig: syn::Signature| check_signature(&sig).unwrap_err().to_string();
        assert!(refused(parse_quote!(async fn f() -> i32)).contains("`async fn`"));
        assert!(
            refused(parse_quote!(async unsafe fn f(p: *const u8) -> i32)).contains("`async fn`")
        );
        assert!(refused(parse_quote!(fn f<T>(x: T))).contains("generic"));
        assert!(refused(parse_quote!(fn f(x: impl Copy))).contains("`impl Trait`"));
        assert!(check_signature(&parse_quote!(const unsafe fn f<'a>(x: &'a i32) -> i32)).is_ok());
    }

    /// `#[no_mangle]` is added unless the author wrote it, in either spelling;
    /// the section is always the splice's own.
    #[test]
    fn no_mangle_is_added_only_when_absent() {
        let export = |item: syn::ItemFn| {
            export_attrs(&item.attrs, ".rspl.10.20", proc_macro2::Span::call_site())
                .unwrap()
                .to_string()
        };
        let added = export(parse_quote!(
            #[inline(never)]
            fn f() {}
        ));
        assert_eq!(added.matches("no_mangle").count(), 1, "{added}");
        assert!(added.contains("\".rspl.10.20\""), "{added}");
        for item in [
            parse_quote!(
                #[unsafe(no_mangle)]
                fn f() {}
            ),
            parse_quote!(
                #[no_mangle]
                fn f() {}
            ),
        ] {
            let kept = export(item);
            assert!(!kept.contains("no_mangle"), "{kept}");
            assert!(kept.contains("\".rspl.10.20\""), "{kept}");
        }
    }

    /// An author's `link_section` would be silently overridden by the splice's.
    #[test]
    fn own_link_section_is_refused() {
        for item in [
            parse_quote!(
                #[unsafe(link_section = ".text.mine")]
                static S: u8 = 0;
            ),
            parse_quote!(
                #[link_section = ".text.mine"]
                static S: u8 = 0;
            ),
        ] {
            let item: syn::ItemStatic = item;
            let msg = export_attrs(&item.attrs, ".rspl.10.20", proc_macro2::Span::call_site())
                .unwrap_err()
                .to_string();
            assert!(msg.contains("cannot also have a `link_section`"), "{msg}");
        }
    }

    #[test]
    fn missing_keys_yield_none() {
        assert_eq!(parse(parse_quote!(end = 0x2000)), (None, Some(0x2000)));
        assert_eq!(parse(parse_quote!()), (None, None));
    }

    /// `0X1000` is the literal `0` with suffix `X1000`; reading its digits
    /// alone aimed the splice at address 0.
    #[test]
    fn uppercase_radix_prefix_is_refused_not_read_as_zero() {
        let msg = refusal(parse_quote!(begin = 0X1000, end = 0x2000));
        assert!(msg.contains("write `0x1000`"), "{msg}");
        let msg = refusal(parse_quote!(begin = 0x1000, end = 0B11));
        assert!(msg.contains("write `0b11`"), "{msg}");
        let msg = refusal(parse_quote!(begin = 0x1000u8, end = 0x2000));
        assert!(msg.contains("unexpected suffix `u8`"), "{msg}");
    }

    #[test]
    fn unknown_repeated_and_non_literal_arguments_are_refused() {
        let msg = refusal(parse_quote!(begin = 0x1000, ends = 0x2000));
        assert!(msg.contains("unknown #[Splice] argument"), "{msg}");
        let msg = refusal(parse_quote!(begin = 0x1000, end = 0x2000, begin = 0x10));
        assert!(msg.contains("`begin` is given more than once"), "{msg}");
        let msg = refusal(parse_quote!(begin = BASE, end = 0x2000));
        assert!(msg.contains("must be an integer literal"), "{msg}");
        let msg = refusal(parse_quote!(begin, end = 0x2000));
        assert!(msg.contains("expected `begin = <address>`"), "{msg}");
        let msg = refusal(parse_quote!(begin = 0x1_0000_0000_0000_0000, end = 0x2000));
        assert!(msg.contains("too large"), "{msg}");
    }
}
