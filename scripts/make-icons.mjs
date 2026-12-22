// Rasterises the logo (see src/app/icon.svg) to favicon.ico and PNG app icons.
import fs from "node:fs";
import zlib from "node:zlib";

const BLUE = [36, 70, 216], WHITE = [255, 255, 255], ORANGE = [255, 79, 31];
const LINES = [[24, 25, 24, 11], [24, 25, 36.5, 33], [24, 25, 11.5, 33]];
const DOTS = [[24, 25, 7, WHITE], [24, 11, 5, ORANGE], [36.5, 33, 5, WHITE], [11.5, 33, 5, WHITE]];

function segment(x, y, [ax, ay, bx, by]) {
  const t = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)));
  return Math.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay));
}
/** Colour at a point in the 48x48 design, or null outside the rounded square. */
function sample(x, y, square) {
  if (!square && Math.hypot(x - Math.max(12, Math.min(36, x)), y - Math.max(12, Math.min(36, y))) > 12) return null;
  for (const [cx, cy, r, c] of DOTS) if (Math.hypot(x - cx, y - cy) <= r) return c;
  return LINES.some((l) => segment(x, y, l) <= 1.75) ? WHITE : BLUE;
}
const crcTable = Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
function chunk(type, data) {
  const body = Buffer.concat([Buffer.from(type), data]);
  let crc = 0xffffffff;
  for (const b of body) crc = crcTable[(crc ^ b) & 255] ^ (crc >>> 8);
  const out = Buffer.alloc(body.length + 8);
  out.writeUInt32BE(data.length, 0);
  body.copy(out, 4);
  out.writeUInt32BE((crc ^ 0xffffffff) >>> 0, body.length + 4);
  return out;
}
function png(size, square = false) {
  const raw = Buffer.alloc(size * (size * 4 + 1)), S = 4;
  for (let j = 0; j < size; j++)
    for (let i = 0; i < size; i++) {
      let r = 0, g = 0, b = 0, hit = 0;
      for (let v = 0; v < S; v++)
        for (let u = 0; u < S; u++) {
          const c = sample(((i + (u + 0.5) / S) * 48) / size, ((j + (v + 0.5) / S) * 48) / size, square);
          if (c) { r += c[0]; g += c[1]; b += c[2]; hit++; }
        }
      const o = j * (size * 4 + 1) + 1 + i * 4;
      if (hit) raw.set([r / hit, g / hit, b / hit, (255 * hit) / (S * S)].map(Math.round), o);
    }
  const head = Buffer.alloc(13);
  head.writeUInt32BE(size, 0);
  head.writeUInt32BE(size, 4);
  head.set([8, 6, 0, 0, 0], 8);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", head), chunk("IDAT", zlib.deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
function ico(sizes) {
  const images = sizes.map((s) => png(s));
  const head = Buffer.alloc(6 + 16 * sizes.length);
  head.writeUInt16LE(1, 2);
  head.writeUInt16LE(sizes.length, 4);
  let offset = head.length;
  sizes.forEach((s, i) => {
    const e = 6 + 16 * i;
    head.set([s, s], e);
    head.writeUInt16LE(1, e + 4);
    head.writeUInt16LE(32, e + 6);
    head.writeUInt32LE(images[i].length, e + 8);
    head.writeUInt32LE(offset, e + 12);
    offset += images[i].length;
  });
  return Buffer.concat([head, ...images]);
}
fs.writeFileSync("src/app/favicon.ico", ico([16, 32, 48]));
fs.writeFileSync("src/app/apple-icon.png", png(180, true));
fs.writeFileSync("public/icon-192.png", png(192));
fs.writeFileSync("public/icon-512.png", png(512));
fs.writeFileSync("public/icon-maskable-512.png", png(512, true));
console.log("icons written");
