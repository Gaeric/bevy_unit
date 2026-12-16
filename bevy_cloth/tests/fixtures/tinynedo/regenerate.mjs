// Run with a fresh, detached checkout of the revision below (see README.md).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { endianness } from "node:os";
import { basename, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const pin = "d191873e9884e951caafde9fc64914d63d9a00c0";
assert.equal(
  process.argv.length,
  3,
  "Usage: node regenerate.mjs /path/to/tinyNeDO",
);
const cwd = resolve(process.argv[2]);
const git = (...args) =>
  execFileSync("git", args, { cwd, encoding: "utf8" }).trim();
assert.equal(git("rev-parse", "HEAD"), pin, "Wrong upstream revision");
git("diff", "--quiet", "HEAD", "--");
assert.equal(
  endianness(),
  "LE",
  "The upstream TNPK decoder uses native-endian typed arrays",
);

execFileSync(process.execPath, ["conformance/pack_scenes.mjs"], {
  cwd,
  stdio: "inherit",
});
const { decodeTnpk, fnv1a64Words } = await import(
  pathToFileURL(resolve(cwd, "conformance/lib/tnpk.mjs"))
);
function readContainer(path, sha256) {
  const bytes = readFileSync(resolve(cwd, path));
  assert.equal(createHash("sha256").update(bytes).digest("hex"), sha256, path);
  return bytes;
}
const pack = readContainer(
  "conformance/out/packs/cloth_hang.tnpk",
  "08e4e783ca5d17a91c53ee4f96a9b8e6200847ab875115333903ef1ed02e405c",
);
const inputs = decodeTnpk(pack);
const golden = decodeTnpk(
  readContainer(
    "conformance/goldens/f32/cloth_hang.tnpk",
    "4fd258175034cc25d1d34eb25a630b7fa4cec24415f3bdc32f8899c98f8bbc60",
  ),
);
assert.deepEqual(
  golden.get("meta.pack_fnv1a64"),
  fnv1a64Words(pack),
  "Golden is for a different pack",
);

const files = new Map();
function record(source, name, type, length) {
  const values = source.get(name);
  assert.ok(
    values instanceof type && values.length === length,
    `Wrong type or size: ${name}`,
  );
  files.set(name, values);
  return values;
}
function csr(prefix, rows, entries) {
  const ptr = record(inputs, `m.${prefix}_row_ptr`, Uint32Array, rows + 1);
  const neighbors = record(
    inputs,
    `m.${prefix}_neighbors`,
    Uint32Array,
    entries,
  );
  assert.equal(ptr[0], 0);
  assert.equal(ptr[rows], entries);
  assert.ok(
    ptr.subarray(1).every((end, row) => end > ptr[row]),
    `Empty or reversed ${prefix} row`,
  );
  assert.ok(
    neighbors.every((id) => id < rows),
    `Invalid ${prefix} neighbor`,
  );
}
function membership(level, children, parents) {
  const ids = record(inputs, `m.${level}_id`, Uint32Array, children);
  const inverseSizes = record(
    inputs,
    `m.${level}_inv_size`,
    Float32Array,
    parents,
  );
  const counts = new Uint32Array(parents);
  for (const id of ids) {
    assert.ok(id < parents, `Invalid ${level} ID: ${id}`);
    counts[id]++;
  }
  for (let i = 0; i < parents; i++) {
    assert.ok(counts[i] > 0, `Empty ${level} ${i}`);
    assert.equal(
      inverseSizes[i],
      Math.fround(1 / counts[i]),
      `${level} ${i} inverse size`,
    );
  }
}
const verts = 625,
  clusters = 40,
  supers = 3;
csr("csr", verts, 4177);
csr("coarse", clusters, 234);
csr("super", supers, 9);
membership("cluster", verts, clusters);
membership("super", clusters, supers);
for (const suffix of ["", "2"]) {
  for (const name of ["grad_in", "last_grad", "last_update"]) {
    record(inputs, `k${suffix}.${name}`, Float32Array, 4 * verts);
  }
  record(inputs, `k${suffix}.log_scale_in`, Float32Array, 3);
  record(golden, `fwd${suffix}.update`, Float32Array, 4 * verts);
  record(golden, `fwd${suffix}.log_scale`, Float32Array, 3);
}

for (const path of [
  "shaders/tiny_nedo_v2.wgsl",
  "shaders/tiny_nedo_v3_super.wgsl",
  "weights/tiny_nedo_v3_w32.f32.bin",
  "weights/tiny_nedo_v3_w32.manifest.json",
  "LICENSE",
  "NOTICE",
]) {
  const bytes = readFileSync(resolve(cwd, path));
  files.set(`../../../src/solver/neural/vendor/${basename(path)}`, bytes);
}
for (const [name, bytes] of files) {
  writeFileSync(new URL(name, import.meta.url), bytes);
}
console.log(
  `Extracted ${files.size} files (${verts} vertices, ${clusters} clusters, ${supers} supers).`,
);
