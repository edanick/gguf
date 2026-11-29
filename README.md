# GGUF

A validation-first, memory-mapped GGUF model-file reader for Silver.

`gguf.qs` reads a GGUF container as an untrusted input: it validates the header,
typed metadata and tensor index before returning anything to the caller, and it
keeps the file mapped so tensor bytes can be read without copying the weight
data. Consumers get a small, explicit API for metadata lookup, tensor lookup
and direct access to the mapped data region; decoding and matrix products stay
in the separate `quantization.qs` bundle.

## Highlights

- **GGUF versions 2 and 3** with strict header checks (magic, version, counts).
- **Typed metadata** for all GGUF scalar types (8/16/32/64-bit signed and
  unsigned integers, f32/f64, bool, string) and arrays of those types. Nested
  arrays are rejected.
- **Tensor index** with names, shapes (innermost dimension first), storage
  format, element/byte counts and both relative and absolute file offsets.
- **Zero-copy reads** through `FileView`: the library never copies tensor data.
  Callers read rows with `fileView().copyInto(...)` and decode them with the
  `quantization.qs` kernels.
- **Defensive parsing**: fixed caps on counts, strings and arrays; every length
  checked against the bytes remaining; overflow-checked tensor extents that
  must lie inside the data region. Malformed files raise `FormatException`
  naming the field and its byte offset, and a failed open never leaks a mapping.
- **Checks and benchmarks** covering a real quantized model and eight classes
  of malformed file.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/gguf.sr` | The reader: cursor, metadata, tensor index, validation and `openModelFile`. |
| `gguf.srp` | Bundle manifest; builds `gguf.qs`. |
| `gguf.qs` | Built Silver library (checked in for consumers). |
| `deps/quantization.qs` | Vendored number formats, block decoders, fused dot products and parallel products. |
| `gguf_checks.srp` / `tests/gguf_checks.sr` | Check program manifest and source. |
| `tests/output/` | Generated malformed fixtures, build log and check executable. |
| `build/minimal.sr` | End-to-end example: metadata, tensor lookup, row decoding. |
| `build/bench.sr`, `build/pbench.sr` | Fused dot-product and multi-worker product benchmarks. |

## Requirements

- The Silver toolchain and a compatible `silverc` compiler. The build commands
  below use the bootstrap compiler at
  `E:\silver\silverc-rs\target\release\silverc.exe`.
- Silver standard-library modules `fileview`, `numberformats`, `blockformats`,
  `exception`, plus `math`, `fs` and `time` for the checks and examples.
- `quantization.qs` vendored under `deps/`; no package manager or network
  access is needed to build.

## Build

Manifests are `.srp` files at the project root. The library must be built
before the check program, because `gguf_checks.srp` imports `gguf.qs`.

```powershell
$silverc = "E:\silver\silverc-rs\target\release\silverc.exe"
$root    = "E:\silver\artificial\gguf"

& $silverc "$root\gguf.srp"          # -> gguf.qs
& $silverc "$root\gguf_checks.srp"   # -> tests/output/gguf_checks.exe
```

The demo manifests under `build/` are standalone programs that import both
bundles. They contain a hard-coded model path; update it before building them.

## Usage

```silver
import * from gguf;
import * from fileview;
import * from rowproducts;
import * from blockformats;
import { FormatException } from exception;

void main() {
    GgufFile model = openModelFile("model.gguf");
    try {
        printline("version " + model.formatVersion()
            + " tensors " + model.tensorCount()
            + " data at " + model.dataOffset());
        printline("architecture " + model.textValue("general.architecture", "?"));
        printline("layers " + model.integerValue("qwen35moe.block_count", -1));

        TensorEntry tensor = model.requireTensor("output_norm.weight");
        int[] packed = new int[2048];
        float64[] values = new float64[8192];
        model.fileView().copyInto(tensor.absoluteOffset, packed, 0, tensor.rowByteLength());
        prepareKernels();
        decodeRow(tensor.format, packed, 0, values, 0, tensor.rowElements());
        printline("first value " + values[0]);
    } catch (FormatException problem) {
        printline("invalid model: " + problem.message);
    }
    model.close();
}
```

`openModelFile` throws `FormatException` for a malformed file and `IOException`
when the file cannot be read. It closes the mapping itself on a validation
failure; callers close a successfully opened file with `model.close()`.

### Public API

| Member | Meaning |
| --- | --- |
| `openModelFile(path)` | Maps and validates a GGUF file; returns a `GgufFile`. |
| `GgufFile.formatVersion()` | GGUF version (2 or 3). |
| `GgufFile.dataOffset()` | Absolute byte offset of the aligned data region. |
| `GgufFile.entryCount()` / `entryAt(index)` | Metadata entries. |
| `GgufFile.tensorCount()` / `tensorAt(index)` | Tensor index entries. |
| `GgufFile.findEntry(key)` / `hasKey(key)` | Metadata lookup; `findEntry` returns `-1` when absent. |
| `GgufFile.integerValue(key, fallback)` | Integer metadata value, or the fallback when absent or not integral. |
| `GgufFile.realValue(key, fallback)` | Numeric metadata value as `float64`, or the fallback. |
| `GgufFile.textValue(key, fallback)` | String metadata value, or the fallback. |
| `GgufFile.booleanValue(key, fallback)` | Boolean metadata value, or the fallback. |
| `GgufFile.findTensor(name)` / `requireTensor(name)` | Tensor lookup; `requireTensor` throws `FormatException` when missing. |
| `GgufFile.fileView()` | The mapped file, for zero-copy reads. |
| `GgufFile.close()` | Releases the mapping. |
| `TensorEntry` | `name`, `dimensions`, `format`, `relativeOffset`, `absoluteOffset`, `elementCount`, `byteLength`; helpers `dimension(i)`, `rowElements()`, `rowCount()`, `rowByteLength()`. |
| `MetadataEntry` | `key`, `valueType`, `elementType`, `integer`, `real`, `text`, `integers`, `reals`, `texts`, `itemCount`, `isArray()`. |
| `metadataUnsigned8()` ... `metadataDouble()` | Constants for the on-disk metadata type codes. |

`TensorEntry.byteLength` is `-1` for a storage format the bundled kernels do
not understand; such tensors are still indexed, but `rowByteLength()` is also
`-1` and no row decode is possible.

### Validation limits

| Field | Cap |
| --- | --- |
| Tensors | 65,536 |
| Metadata entries | 65,536 |
| String length | 64 MiB |
| Array items | 16,777,216 |
| Tensor dimensions | 1–4 |
| `general.alignment` | Power of two, at most 65,536 (default 32) |

## Tests

```powershell
& $silverc "$root\gguf_checks.srp"
Set-Location "$root\tests"
& ".\output\gguf_checks.exe"
```

`tests/gguf_checks.sr` expects a real quantized model at the hard-coded path
`D:/llengine test/Qwen3.6-35B-A3B-UD-IQ1_M.gguf`. When that file is absent the
program prints `SKIP` and exits without running any checks; edit the path in
the source to test a different model. With the model present, the program
verifies header fields and metadata against known values, compares decoded row
sums, RMS and sample elements against an independent decoder for six tensors,
and asserts that eight malformed fixtures (bad magic, bad version, truncated
header, huge counts, huge string, huge array, tensor outside the file, and a
cut real header) are refused. Failed expectations print `FAIL` and the program
exits with status 1.

## Benchmarks

`build/bench.srp` builds `bench.exe`, which reports fused dot-product cost in
nanoseconds per weight for several tensor formats. `build/pbench.srp` builds
`pbench.exe`, which compares multi-worker products over the mapped file with a
single-threaded loop. Both use the same hard-coded model path as the checks.

## Ownership and layering

- **Layer:** shared model-file parsing, alongside the `.safetensors` reader.
- **Depends on:** Silver standard `fileview`, `numberformats`, `blockformats`
  and `exception`, plus the vendored `quantization.qs` for kernels.
- **Owns:** GGUF header validation, typed metadata, the tensor index and
  read-only mapped access to tensor data.
- **Does not duplicate:** quantization decoders, dot products and parallel
  products come from `quantization.qs`; model inference is out of scope.

## Known limitations

- Read-only: there is no GGUF writer or serializer in this repository.
- The demo, check and benchmark programs use a hard-coded local model path.
- GGUF versions outside 2–3, nested metadata arrays and tensors with more than
  four dimensions are rejected.
- A full check run depends on an external model file; without it the checks
  are skipped rather than failed.
- No license file is included yet; the manifests carry `Copyright 2026`,
  author `Silver`.
