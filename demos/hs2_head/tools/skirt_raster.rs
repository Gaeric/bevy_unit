//! C2b offline orthographic z-buffer. stdin: repeated u32 count, then
//! count triangles of 3 (x_px, y_px, depth, r, g, b) f32 vertices, all LE.
//! stdout: packed RGB8 per frame. No GPU, window, cargo or solver dependencies.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<usize>().unwrap());
    let (w, h) = (args.next().unwrap(), args.next().unwrap());
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut header = [0; 4];
    let mut buffer = Vec::new();
    let mut background = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let shade = (16 * y / h) as u8;
        for _ in 0..w {
            background.extend_from_slice(&[17 + shade, 25 + shade, 39 + shade]);
        }
    }
    while input.read_exact(&mut header).is_ok() {
        buffer.resize(u32::from_le_bytes(header) as usize * 72, 0);
        input.read_exact(&mut buffer)?;
        let mut pixels = background.clone();
        let mut depth = vec![f32::NEG_INFINITY; w * h];
        for triangle in buffer.chunks_exact(72) {
            let mut data = triangle
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()));
            let [a, b, c]: [[f32; 6]; 3] =
                std::array::from_fn(|_| std::array::from_fn(|_| data.next().unwrap()));
            let (bx, by, cx, cy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
            let det = bx * cy - by * cx;
            if det == 0.0 {
                continue;
            }
            let span = |k: usize, limit| {
                let low = a[k].min(b[k]).min(c[k]) as usize;
                let high = a[k].max(b[k]).max(c[k]).ceil() as usize;
                low..high.min(limit)
            };
            for y in span(1, h) {
                for x in span(0, w) {
                    let (dx, dy) = (x as f32 + 0.5 - a[0], y as f32 + 0.5 - a[1]);
                    let u = (dx * cy - dy * cx) / det;
                    let v = (dy * bx - dx * by) / det;
                    if u.min(v).min(1.0 - u - v) < -1e-6 {
                        continue;
                    }
                    let interp = |k: usize| a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]);
                    let i = y * w + x;
                    let z = interp(2);
                    if z > depth[i] {
                        depth[i] = z;
                        for j in 0..3 {
                            pixels[3 * i + j] = interp(3 + j) as u8;
                        }
                    }
                }
            }
        }
        output.write_all(&pixels)?;
        output.flush()?;
    }
    Ok(())
}
