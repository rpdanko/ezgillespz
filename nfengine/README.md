# nfengine: the Rust rule engine and the BNGL grammar

The network-free engine (`ezgillespz.nf`) needs a rule engine that matches rules on species and applies them: `rbe`,
written in Rust and loaded as a Python extension module. This folder holds its source and the grammar the BNGL front
end is generated from.

| Folder | What |
|---|---|
| `rust/` | the crate `rbe` 0.6.0-dev.3: `model.rs` (model from JSON, energy patterns), `cx.rs` (complexes, parsing, splitting), `canon.rs` (canonical keys: colour refinement and individualisation, no external library), `engine.rs` (matching, rule application, multiplicities, energy pattern weights and Arrhenius rates), `lazy.rs` (the kernel's dictionary, filled on demand), `fast.rs`, `lib.rs` (Python interface, PyO3) |
| `bngl_grammar/` | BNG3's BNGL grammar (RuleWorld/bng3 commit 744073e) for the Python target; the generated parser is `ezgillespz/nf/bngl_antlr/` |

## Installing rbe

**From CI (no Rust needed).** The workflow `tests`, job `network-free`, builds the Linux wheel on every pull request
and every push to `main` (on request while the repository is private: Actions > tests > Run workflow); a full run (the
`full` box) builds the Windows and macOS wheels too. Open the run on GitHub, download the artifact `rbe-wheel-<os>`,
and:

    pip install rbe-0.6.0.dev3-cp39-abi3-<platform>.whl

The wheel is abi3: one file serves CPython 3.9 and later.

**From source.** With a Rust toolchain (https://rustup.rs) and maturin:

    pip install maturin
    maturin build --release -m nfengine/rust/Cargo.toml -o dist
    pip install dist/rbe-*.whl

The first build fetches the crates in `Cargo.lock` from crates.io and takes about a minute.

**Check.**

    python -c "import ezgillespz.nf as nf; print(nf.available(), nf.rbe_version())"

`ezgillespz.nf` needs rbe 0.5.0 or later (the dictionary key layout `rule << 54 | species << 27 | species`); models with
energy patterns need 0.6 (`rbe.FEATURES` 5), and with an older engine they are refused with that message.
`LazyRuleModel(class_inputs=True)` needs 0.6.0-dev.3 (`rbe.FEATURES` 6: `lazy_init(class_inputs=)`, `lazy_rule_inputs`);
with an older engine it raises a RuntimeError naming the rebuild, and the default `class_inputs=False` runs on any 0.6.

## BNGL input

The front end (`ezgillespz.nf.bngl_front`) parses BNGL with BNG3's grammar (pure Python; `pip install
antlr4-python3-runtime==4.13.2`) and gets the XML the engine reads from BNG3's Python package, BNG3's `bng_cpp`
(environment `BNG3_CPP`), or BioNetGen 2 (`BNG2.pl`, needs Perl), in that order. Models given as BioNetGen XML
(`writeXML()`) need none of these.

Regenerating the parser after a grammar change (antlr-ng 1.0.10, from npm):

    cd nfengine/bngl_grammar
    antlr-ng -Dlanguage=Python3 --generate-visitor true --generate-listener false -o ../../ezgillespz/nf/bngl_antlr BNGLexer.g4 BNGParser.g4

Every rbe wheel carries `rust/THIRD_PARTY_LICENSES.md`, the licences of the Rust crates compiled into it (in the
wheel's `.dist-info/licenses/`). Regenerate it after any change to `Cargo.lock`, and commit it with the change:

    cd nfengine/rust && cargo fetch && python third_party_licenses.py

## Where this came from

The network-free work's frozen "kernels v1" (6 October 2026, in the research folder),
moved in unchanged apart from imports and file locations. Development continues there from rbe 0.6.0-dev (energy
patterns). `tests/test_nf.py` holds end-state digests recorded from the frozen copy, so a later sync shows at once
whether results changed.

Energy patterns (7 October 2026): the research folder's engine and the Python changes that use it, against the frozen
v1. 0.6.0-dev.1 added energy patterns; 0.6.0-dev.2 makes the dictionary fill reuse each species' match classes and its
energy-pattern weights (found when the species is first seen) instead of working them out again per entry, with
identical results. Built from this source, the package gives the research folder's dev1 walkers, event counts and
dictionary tables on all 36 models of `validation/nf/fill_identity.py` (reference:
`results/archive_nf/fill_identity_0.6.0.dev1.json`; dev1 and dev2 alike), and the frozen v1's end states on everything
else.
