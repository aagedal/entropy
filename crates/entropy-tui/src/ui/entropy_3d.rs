//! Procedural 3D Unicode Braille startup animation illustrating thermodynamic entropy:
//!
//! 1. **Order & Pulse** — a solid, beveled 3D `"E"` rotates smoothly while a radial energy pulse
//!    ripples across its lit facets.
//! 2. **Dispersion** — energy exceeds cohesion and the `"E"` fractures into hundreds of 3D
//!    particles drifting outward along swirling turbulent trajectories.
//! 3. **Gravity Wave & Implosion** — a contracting gravitational wavefront sweeps inward, pulling
//!    the dispersed cloud along spiral paths back into the `"E"` lattice.
//! 4. **Re-Formation** — particles lock back into the rotating 3D `"E"` with a brief specular
//!    flash, seamlessly looping back to Phase 1.
//!
//! Pure Rust with zero external graphics dependencies; renders into 2×4 Unicode Braille cells
//! (`U+2800..=U+28FF`) with a subpixel Z-buffer, directional lighting, terminal cell aspect-ratio
//! correction, and graceful `NO_COLOR` / ANSI-16 degradation.

use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;

use super::{blend_color, c_accent, c_accent_alt, c_border_subtle, c_branch, c_surface_fg};

/// Total frames per seamless entropy cycle (~8.0 s at 50 ms welcome cadence).
pub const LOOP_TICKS: usize = 160;

/// Phase of the thermodynamic entropy cycle for UI captions and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntropyPhase {
    /// Solid 3D `"E"` rotating with an internal energy pulse.
    OrderPulse,
    /// Particles breaking free and dispersing across 3D space.
    Dispersion,
    /// Contracting gravity wave pulling dispersed particles back inward.
    GravityWave,
    /// Particles locking back into the ordered `"E"` with a specular flash.
    Reformation,
}

impl EntropyPhase {
    pub fn from_unit(t: f32) -> Self {
        let t = t.rem_euclid(1.0);
        if t < 0.30 {
            Self::OrderPulse
        } else if t < 0.62 {
            Self::Dispersion
        } else if t < 0.88 {
            Self::GravityWave
        } else {
            Self::Reformation
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OrderPulse => "order",
            Self::Dispersion => "dispersion",
            Self::GravityWave => "gravity wave",
            Self::Reformation => "re-order",
        }
    }
}

/// Braille dot bitmask indexed by `(row_in_cell * 2 + col_in_cell)` for a 2×4 cell.
const DOT_BITS: [u8; 8] = [0x01, 0x08, 0x02, 0x10, 0x04, 0x20, 0x40, 0x80];

#[derive(Clone, Copy)]
struct Particle {
    /// Rest position on the 3D beveled `"E"` geometry.
    home: [f32; 3],
    /// Outward surface normal on the `"E"` for directional lighting.
    normal: [f32; 3],
    /// Deterministic dispersion target offset in 3D space.
    drift: [f32; 3],
    /// Orbital swirl axis/rate multiplier during dispersion and implosion.
    swirl: f32,
    /// Staggered threshold in `0.0..=1.0` so dispersion & capture ripple organically.
    stagger: f32,
    /// Radial distance from the `"E"` center (used for energy-pulse & wavefront timing).
    radius: f32,
}

/// Deterministic splitmix-style hash returning `0.0..1.0`.
#[inline]
fn hash_f32(mut x: u32) -> f32 {
    x = x.wrapping_add(0x9E37_79B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

/// Evaluates whether `(x, y)` lies inside the crisp geometric `"E"` glyph silhouette.
#[inline]
fn inside_e(x: f32, y: f32) -> bool {
    let spine = (-0.58..=-0.22).contains(&x) && (-0.80..=0.80).contains(&y);
    let top = (-0.58..=0.58).contains(&x) && (0.46..=0.80).contains(&y);
    let mid = (-0.58..=0.38).contains(&x) && (-0.16..=0.16).contains(&y);
    let bot = (-0.58..=0.58).contains(&x) && (-0.80..=-0.46).contains(&y);
    spine || top || mid || bot
}

/// Estimates an outward 2D boundary normal for side-wall particles on the `"E"`.
fn boundary_normal_2d(x: f32, y: f32, step: f32) -> Option<[f32; 2]> {
    let mut gx = 0.0f32;
    let mut gy = 0.0f32;
    for (dx, dy) in [
        (step, 0.0),
        (-step, 0.0),
        (0.0, step),
        (0.0, -step),
        (step, step),
        (-step, step),
        (step, -step),
        (-step, -step),
    ] {
        if !inside_e(x + dx, y + dy) {
            gx += dx;
            gy += dy;
        }
    }
    let len = gx.hypot(gy);
    if len > 1e-4 {
        Some([gx / len, gy / len])
    } else {
        None
    }
}

fn make_particle(home: [f32; 3], normal: [f32; 3], seed: u32) -> Particle {
    let u = hash_f32(seed.wrapping_mul(3).wrapping_add(1));
    let v = hash_f32(seed.wrapping_mul(3).wrapping_add(2));
    let w = hash_f32(seed.wrapping_mul(3).wrapping_add(3));
    let theta = u * TAU;
    let phi = (2.0 * v - 1.0).acos();
    let spread = 0.55 + 0.95 * w.powf(0.65);

    // Blend radial outward vector from home with isotropic 3D scatter so the `"E"` visibly
    // expands and dissolves into an energetic cloud across the whole stage.
    let home_r = (home[0] * home[0] + home[1] * home[1] + home[2] * home[2]).sqrt();
    let dir_x = home[0] / home_r.max(0.15);
    let dir_y = home[1] / home_r.max(0.15);
    let sx = phi.sin() * theta.cos();
    let sy = phi.sin() * theta.sin();
    let sz = phi.cos();

    let drift = [
        (dir_x * 0.45 + sx * 0.85) * spread * 1.15,
        (dir_y * 0.45 + sy * 0.85) * spread * 0.92,
        (home[2] * 1.4 + sz * 0.90) * spread,
    ];
    let swirl = (if seed.is_multiple_of(2) { 1.0 } else { -1.0 }) * (1.2 + 1.8 * u);
    let stagger = (home_r * 0.55 + 0.45 * v).clamp(0.0, 1.0);
    Particle {
        home,
        normal,
        drift,
        swirl,
        stagger,
        radius: home_r,
    }
}

/// Builds a deterministic 3D volumetric `"E"` particle cloud at the requested sampling step and
/// extruded side-wall depth ribs.
fn build_particle_cloud(step: f32, depth_ribs: &[f32], capacity: usize) -> Vec<Particle> {
    let mut pts = Vec::with_capacity(capacity);
    let half_z = 0.22f32;
    let mut seed = 1u32;

    let mut y = -0.80f32;
    while y <= 0.805 {
        let mut x = -0.58f32;
        while x <= 0.585 {
            if inside_e(x, y) {
                let edge_norm = boundary_normal_2d(x, y, step);
                // Front and back lit faces (slight bevel normal tilt on rim points).
                let (fnx, fny, fnz) = match edge_norm {
                    Some([nx, ny]) => (nx * 0.35, ny * 0.35, 0.937),
                    None => (0.0, 0.0, 1.0),
                };
                pts.push(make_particle([x, y, half_z], [fnx, fny, fnz], seed));
                seed = seed.wrapping_add(1);
                pts.push(make_particle([x, y, -half_z], [fnx, fny, -fnz], seed));
                seed = seed.wrapping_add(1);

                // Extruded 3D side-wall depth ribs along the silhouette boundary.
                if let Some([nx, ny]) = edge_norm {
                    for &z_step in depth_ribs {
                        pts.push(make_particle([x, y, z_step], [nx, ny, 0.0], seed));
                        seed = seed.wrapping_add(1);
                    }
                }
            }
            x += step;
        }
        y += step;
    }
    pts
}

/// Lazily builds the deterministic 3D volumetric `"E"` particle cloud (front/back faces +
/// extruded beveled side walls) sized for the compact welcome stage.
fn particles() -> &'static [Particle] {
    static CLOUD: OnceLock<Vec<Particle>> = OnceLock::new();
    CLOUD.get_or_init(|| build_particle_cloud(0.088, &[-0.11, 0.0, 0.11], 900))
}

/// High-density volumetric `"E"` particle cloud (~3,300 particles) for full-screen `/entropy full`.
fn particles_hires() -> &'static [Particle] {
    static CLOUD_HIRES: OnceLock<Vec<Particle>> = OnceLock::new();
    CLOUD_HIRES.get_or_init(|| {
        build_particle_cloud(0.032, &[-0.18, -0.12, -0.06, 0.0, 0.06, 0.12, 0.18], 3800)
    })
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smootherstep(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Precomputed 3D Euler rotation matrix (`Ry` -> `Rx` -> `Rz`) computed once per frame so the
/// particle loop avoids ~5,400 redundant `sin_cos()` calls at 20 FPS.
#[derive(Clone, Copy)]
struct Rotation3D {
    m: [[f32; 3]; 3],
}

impl Rotation3D {
    #[inline]
    fn from_euler(rot_x: f32, rot_y: f32, rot_z: f32) -> Self {
        let (sy, cy) = rot_y.sin_cos();
        let (sx, cx) = rot_x.sin_cos();
        let (sz, cz) = rot_z.sin_cos();
        // Matches:
        // x1 = x*cy + z*sy; z1 = -x*sy + z*cy
        // y2 = y*cx - z1*sx; z2 = y*sx + z1*cx
        // out = [x1*cz - y2*sz, x1*sz + y2*cz, z2]
        let r00 = cy * cz - sy * sx * sz;
        let r01 = -cx * sz;
        let r02 = sy * cz + cy * sx * sz;
        let r10 = cy * sz + sy * sx * cz;
        let r11 = cx * cz;
        let r12 = sy * sz - cy * sx * cz;
        let r20 = -sy * cx;
        let r21 = sx;
        let r22 = cy * cx;
        Self {
            m: [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]],
        }
    }

    #[inline]
    fn apply(self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        [
            self.m[0][0] * x + self.m[0][1] * y + self.m[0][2] * z,
            self.m[1][0] * x + self.m[1][1] * y + self.m[1][2] * z,
            self.m[2][0] * x + self.m[2][1] * y + self.m[2][2] * z,
        ]
    }
}

/// Best-effort pixel aspect ratio `(cell_w / cell_h)` queried once from the terminal.
/// Falls back to `0.5` (typical 1:2 monospace cell) when pixel dimensions aren't reported.
fn terminal_cell_aspect() -> f32 {
    static ASPECT: OnceLock<f32> = OnceLock::new();
    *ASPECT.get_or_init(|| {
        if let Ok(ws) = crossterm::terminal::window_size()
            && ws.columns > 0
            && ws.rows > 0
            && ws.width > ws.columns
            && ws.height > ws.rows
        {
            let cw = f32::from(ws.width) / f32::from(ws.columns);
            let ch = f32::from(ws.height) / f32::from(ws.rows);
            let ratio = cw / ch;
            if (0.30..=0.85).contains(&ratio) {
                return ratio;
            }
        }
        0.5
    })
}

/// Renders one frame of the rotating 3D Braille `"E"` entropy animation as `rows` lines of
/// `cols`-wide styled [`Span`]s.
///
/// The cycle loops seamlessly every [`LOOP_TICKS`] ticks (`tick % LOOP_TICKS`).
pub fn render_entropy_3d_rows(
    tick: usize,
    cols: usize,
    rows: usize,
    has_color: bool,
) -> Vec<Vec<Span<'static>>> {
    render_entropy_3d_rows_impl(tick, cols, rows, has_color, false)
}

/// Renders a high-resolution frame of the 3D Braille `"E"` entropy animation (~3,300 volumetric
/// particles and dense harmonic gravity-wave rings) intended for full-screen `/entropy full`.
pub fn render_entropy_3d_rows_hires(
    tick: usize,
    cols: usize,
    rows: usize,
    has_color: bool,
) -> Vec<Vec<Span<'static>>> {
    render_entropy_3d_rows_impl(tick, cols, rows, has_color, true)
}

fn render_entropy_3d_rows_impl(
    tick: usize,
    cols: usize,
    rows: usize,
    has_color: bool,
    high_res: bool,
) -> Vec<Vec<Span<'static>>> {
    if cols == 0 || rows == 0 {
        return Vec::new();
    }
    let t = (tick % LOOP_TICKS) as f32 / (LOOP_TICKS as f32);
    let phase = EntropyPhase::from_unit(t);

    // Continuous seamless rotation: completes 1 full turn over [0, 1) starting at an angled 3D pose.
    let base_yaw = -0.34f32;
    let rot_y = base_yaw + t * TAU;
    let rot_x = 0.16 + (t * TAU).sin() * 0.14;
    let rot_z = (t * TAU * 2.0).sin() * 0.05;

    // Phase 1 energy pulse (two crisp beats ramping into dispersion).
    let pulse_env = if t < 0.34 {
        let p = (t / 0.34).clamp(0.0, 1.0);
        (p * PI * 2.0).sin().abs() * (0.45 + 0.55 * p)
    } else {
        0.0
    };
    let pulse_radius = if t < 0.34 {
        ((t * 6.0) % 1.0) * 1.15
    } else {
        -1.0
    };

    // Phase 3 contracting gravity wave ring (`r` shrinks from 1.70 -> 0.06 across t in 0.62..0.88).
    let wave_progress = smoothstep(0.62, 0.88, t);
    let wave_active = (0.61..0.90).contains(&t);
    let wave_radius = 1.72 * (1.0 - wave_progress) + 0.05;

    // Phase 4 order-restored specular flash.
    let reform_flash = if t >= 0.86 {
        let u = (t - 0.86) / 0.14;
        (u * PI).sin().powf(1.5)
    } else {
        0.0
    };

    let dot_w = cols * 2;
    let dot_h = rows * 4;
    let total_dots = dot_w * dot_h;
    let total_cells = cols * rows;

    #[derive(Default)]
    struct RasterScratch {
        dot_mask: Vec<u8>,
        cell_best_z: Vec<f32>,
        cell_color: Vec<Color>,
        cell_bold: Vec<bool>,
        sub_z: Vec<f32>,
    }

    thread_local! {
        static SCRATCH: std::cell::RefCell<RasterScratch> =
            std::cell::RefCell::new(RasterScratch::default());
    }

    SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.dot_mask.clear();
        s.dot_mask.resize(total_cells, 0u8);
        s.cell_best_z.clear();
        s.cell_best_z.resize(total_cells, f32::NEG_INFINITY);
        s.cell_color.clear();
        s.cell_color.resize(total_cells, Color::Reset);
        s.cell_bold.clear();
        s.cell_bold.resize(total_cells, false);
        s.sub_z.clear();
        s.sub_z.resize(total_dots, f32::NEG_INFINITY);

        let RasterScratch {
            dot_mask,
            cell_best_z,
            cell_color,
            cell_bold,
            sub_z,
        } = &mut *s;

    // Projection parameters compensating for 2×4 Braille subpixel aspect vs terminal cell aspect.
    // A single Braille dot has pixel aspect ratio: (cell_w / 2) / (cell_h / 4) = 2 * (cell_w / cell_h).
    let dot_aspect = 2.0 * terminal_cell_aspect();
    let half_dw = (dot_w as f32) * 0.5;
    let half_dh = (dot_h as f32) * 0.5;
    let scale_y = (dot_h as f32) * if high_res { 0.44 } else { 0.48 };
    let scale_x = scale_y / dot_aspect.max(0.4);
    let cam_dist = 3.35f32;

    // Key light from front-top-right (normalized).
    let light_dir = [0.42f32, 0.58, 0.70];

    let accent = c_accent();
    let accent_alt = c_accent_alt();
    let branch = c_branch();
    let surface_fg = c_surface_fg();
    let dim_col = c_border_subtle();

    let mut plot_dot = |px_f: f32, py_f: f32, z: f32, col: Color, bold: bool| {
        let px = px_f.round() as isize;
        let py = py_f.round() as isize;
        if px < 0 || py < 0 || (px as usize) >= dot_w || (py as usize) >= dot_h {
            return;
        }
        let ux = px as usize;
        let uy = py as usize;
        let sub_idx = uy * dot_w + ux;
        if z < sub_z[sub_idx] {
            return;
        }
        sub_z[sub_idx] = z;

        let cx = ux / 2;
        let cy = uy / 4;
        let cell_idx = cy * cols + cx;
        let bit_idx = (uy % 4) * 2 + (ux % 2);
        dot_mask[cell_idx] |= DOT_BITS[bit_idx];
        if z >= cell_best_z[cell_idx] {
            cell_best_z[cell_idx] = z;
            cell_color[cell_idx] = col;
            cell_bold[cell_idx] = bold;
        }
    };

    // 1. Project and rasterize all 3D `"E"` particles across the entropy lifecycle.
    let rot = Rotation3D::from_euler(rot_x, rot_y, rot_z);
    let cloud = if high_res {
        particles_hires()
    } else {
        particles()
    };
    for p in cloud {
        // Compute per-particle dispersion factor `disp` in `0.0..=1.0`.
        let disp = if t < 0.30 {
            0.0
        } else if t < 0.62 {
            // Staggered outward breakaway so the pulse ripples through the `"E"`.
            let start = 0.28 + p.stagger * 0.14;
            smootherstep((t - start) / 0.22)
        } else if t < 0.90 {
            // Gravity wave captures particles from the outside in, accelerating them home.
            let capture_start = 0.61 + (1.0 - p.stagger) * 0.11;
            1.0 - smootherstep((t - capture_start) / 0.19)
        } else {
            0.0
        };

        // Gentle radial energy breath while ordered.
        let pulse_ring_hit = if pulse_radius >= 0.0 {
            (1.0 - (p.radius - pulse_radius).abs() / 0.28).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let scale = 1.0 + pulse_env * 0.09 + pulse_ring_hit * 0.06 + reform_flash * 0.06;

        // Apply orbital vortex swirl proportional to dispersion so particles curve gracefully.
        // Skip trig completely when `disp == 0.0` (Phase 1 OrderPulse & Phase 4 Reformation tail).
        let (swirled_x, swirled_y, dz) = if disp > 0.0 {
            let swirl_angle = disp * p.swirl * (1.0 + 0.5 * (t * TAU).sin());
            let (sw_s, sw_c) = swirl_angle.sin_cos();
            let dx = p.drift[0] * disp;
            let dy = p.drift[1] * disp;
            let dz = p.drift[2] * disp;
            (dx * sw_c - dy * sw_s, dx * sw_s + dy * sw_c, dz)
        } else {
            (0.0, 0.0, 0.0)
        };

        // Subtle gravity-wave pinch boost right as the wave sweeps past this particle.
        let pinch = if wave_active && disp > 0.02 {
            let cur_r = (p.home[0] + swirled_x).hypot(p.home[1] + swirled_y);
            (1.0 - (cur_r - wave_radius).abs() / 0.30).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let pos_local = [
            p.home[0] * scale + swirled_x,
            p.home[1] * scale + swirled_y,
            p.home[2] * scale + dz,
        ];
        let pos = rot.apply(pos_local);
        let norm = rot.apply(p.normal);

        let depth = cam_dist - pos[2];
        if depth <= 0.35 {
            continue;
        }
        let inv_z = cam_dist / depth;
        let sx = half_dw + pos[0] * scale_x * inv_z;
        let sy = half_dh - pos[1] * scale_y * inv_z;

        let col = if !has_color {
            Color::Reset
        } else {
            let ndotl = (norm[0] * light_dir[0] + norm[1] * light_dir[1] + norm[2] * light_dir[2])
                .clamp(0.0, 1.0);
            let lit = 0.28 + 0.72 * ndotl;
            if disp < 0.05 {
                let facet = blend_color(accent_alt, accent, lit);
                let pulsed = blend_color(
                    facet,
                    surface_fg,
                    (pulse_ring_hit * 0.65 + reform_flash * 0.70).clamp(0.0, 0.85),
                );
                blend_color(dim_col, pulsed, (0.45 + 0.55 * lit).clamp(0.0, 1.0))
            } else {
                // High-entropy dispersed particles shift from accent -> accent_alt -> branch,
                // brightening sharply as the contracting gravity wave hits them.
                let cooled = blend_color(accent, branch, (disp * 0.85).clamp(0.0, 1.0));
                let shimmer = blend_color(cooled, accent_alt, (0.35 + 0.65 * lit).clamp(0.0, 1.0));
                let energized = blend_color(shimmer, surface_fg, (pinch * 0.78).clamp(0.0, 0.85));
                let depth_fade = ((pos[2] + 1.4) / 2.6).clamp(0.32, 1.0);
                blend_color(dim_col, energized, depth_fade)
            }
        };
        let is_bold = has_color
            && (reform_flash > 0.35
                || pulse_ring_hit > 0.55
                || pinch > 0.55
                || (disp < 0.1 && pos[2] > 0.08));

        plot_dot(sx, sy, pos[2], col, is_bold);
    }

    // 2. Render the luminous contracting gravity wave ring during Phase 3 (`GravityWave`).
    if wave_active {
        let wave_alpha = smoothstep(0.61, 0.66, t) * (1.0 - smoothstep(0.84, 0.90, t));
        if wave_alpha > 0.05 {
            let wave_samples = if high_res { 240usize } else { 64usize };
            let wave_rot = Rotation3D::from_euler(rot_x * 0.6, rot_y * 0.35, 0.0);
            let rings: &[(f32, f32, bool)] = if high_res {
                &[(1.0, 1.0, true), (1.12, 0.42, false)]
            } else {
                &[(1.0, 1.0, true)]
            };
            for &(radius_mul, alpha_mul, allow_bold) in rings {
                let eff_alpha = wave_alpha * alpha_mul;
                for i in 0..wave_samples {
                    let a = (i as f32 / wave_samples as f32) * TAU + t * 4.0;
                    // Subtle standing-wave ripple around the gravitational ring.
                    let ripple = 1.0 + 0.045 * (a * 6.0 - t * TAU * 4.0).sin();
                    let r = wave_radius * radius_mul * ripple;
                    let (sa, ca) = a.sin_cos();
                    let wx = r * ca;
                    let wy = r * sa * 0.86;
                    let wz = (a * 2.0).sin() * 0.12;
                    let pos = wave_rot.apply([wx, wy, wz]);
                    let depth = cam_dist - pos[2];
                    if depth <= 0.35 {
                        continue;
                    }
                    let inv_z = cam_dist / depth;
                    let sx = half_dw + pos[0] * scale_x * inv_z;
                    let sy = half_dh - pos[1] * scale_y * inv_z;
                    let col = if has_color {
                        let ring_col = blend_color(
                            branch,
                            surface_fg,
                            (0.45 + 0.50 * eff_alpha).clamp(0.0, 1.0),
                        );
                        blend_color(dim_col, ring_col, eff_alpha)
                    } else {
                        Color::Reset
                    };
                    // Draw slightly in front of distant particles so the gravity wave reads clearly.
                    plot_dot(
                        sx,
                        sy,
                        pos[2] + 0.15,
                        col,
                        allow_bold && has_color && wave_alpha > 0.4,
                    );
                }
            }
        }
    }

    // 3. Convert dot masks into `rows` lines of styled Unicode Braille spans, merging adjacent
    //    cells with identical style to minimize allocations.
    let mut out = Vec::with_capacity(rows);
    let _ = phase; // kept explicit for readability / future phase styling
    for cy in 0..rows {
        let mut line_spans: Vec<Span<'static>> = Vec::with_capacity(cols);
        let mut run_text = String::with_capacity(cols * 3);
        let mut run_style: Option<Style> = None;

        for cx in 0..cols {
            let idx = cy * cols + cx;
            let mask = dot_mask[idx];
            let ch = if mask == 0 {
                ' '
            } else {
                char::from_u32(0x2800 + u32::from(mask)).unwrap_or(' ')
            };
            let style = if mask == 0 || !has_color {
                Style::default()
            } else if cell_bold[idx] {
                Style::default()
                    .fg(cell_color[idx])
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(cell_color[idx])
            };
            if run_style == Some(style) {
                run_text.push(ch);
            } else {
                if let Some(prev) = run_style.take()
                    && !run_text.is_empty()
                {
                    line_spans.push(Span::styled(std::mem::take(&mut run_text), prev));
                }
                run_text.push(ch);
                run_style = Some(style);
            }
        }
        if let Some(prev) = run_style
            && !run_text.is_empty()
        {
            line_spans.push(Span::styled(run_text, prev));
        }
        out.push(line_spans);
    }
    out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows_to_text(rows: &[Vec<Span<'static>>]) -> String {
        rows.iter()
            .map(|r| r.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn braille_dot_count(text: &str) -> usize {
        text.chars()
            .filter_map(|c| {
                let code = c as u32;
                (0x2801..=0x28FF)
                    .contains(&code)
                    .then(|| (code - 0x2800).count_ones() as usize)
            })
            .sum()
    }

    #[test]
    fn entropy_3d_cycles_through_order_dispersion_gravity_wave_and_reformation() {
        let f_order = rows_to_text(&render_entropy_3d_rows(0, 22, 6, true));
        let f_pulse = rows_to_text(&render_entropy_3d_rows(28, 22, 6, true));
        let f_disp = rows_to_text(&render_entropy_3d_rows(76, 22, 6, true));
        let f_wave = rows_to_text(&render_entropy_3d_rows(118, 22, 6, true));
        let f_reform = rows_to_text(&render_entropy_3d_rows(150, 22, 6, true));

        for (name, frame) in [
            ("order", &f_order),
            ("pulse", &f_pulse),
            ("dispersion", &f_disp),
            ("gravity_wave", &f_wave),
            ("reformation", &f_reform),
        ] {
            assert!(
                braille_dot_count(frame) > 40,
                "expected visible 3D Braille dots in `{name}` phase:\n{frame}"
            );
        }
        // Distinct frames across the entropy lifecycle and seamless loop wrap.
        assert_ne!(f_order, f_pulse);
        assert_ne!(f_order, f_disp);
        assert_ne!(f_disp, f_wave);
        assert_eq!(f_order, rows_to_text(&render_entropy_3d_rows(LOOP_TICKS, 22, 6, true)));
        assert_eq!(EntropyPhase::from_unit(0.10), EntropyPhase::OrderPulse);
        assert_eq!(EntropyPhase::from_unit(0.45), EntropyPhase::Dispersion);
        assert_eq!(EntropyPhase::from_unit(0.75), EntropyPhase::GravityWave);
        assert_eq!(EntropyPhase::from_unit(0.95), EntropyPhase::Reformation);
    }

    #[test]
    fn entropy_3d_no_color_mode_emits_plain_styles_and_handles_zero_size() {
        assert!(render_entropy_3d_rows(0, 0, 6, false).is_empty());
        assert!(render_entropy_3d_rows(0, 20, 0, false).is_empty());
        let rows = render_entropy_3d_rows(40, 18, 5, false);
        assert_eq!(rows.len(), 5);
        for row in &rows {
            for span in row {
                assert_eq!(span.style.fg, None);
            }
        }
    }

    #[test]
    fn entropy_3d_hires_renders_denser_fullscreen_detail_and_loops_seamlessly() {
        let std_frame = rows_to_text(&render_entropy_3d_rows(0, 120, 36, true));
        let hi_frame = rows_to_text(&render_entropy_3d_rows_hires(0, 120, 36, true));
        let hi_wrap = rows_to_text(&render_entropy_3d_rows_hires(LOOP_TICKS, 120, 36, true));
        let hi_wave = rows_to_text(&render_entropy_3d_rows_hires(118, 120, 36, true));
        assert!(
            braille_dot_count(&hi_frame) > braille_dot_count(&std_frame) * 2,
            "expected hi-res cloud to populate significantly more dots on a large canvas ({} vs {})",
            braille_dot_count(&hi_frame),
            braille_dot_count(&std_frame),
        );
        assert_eq!(hi_frame, hi_wrap);
        assert_ne!(hi_frame, hi_wave);
    }
}
