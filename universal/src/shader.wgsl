struct Uniforms {
    camera_pos: vec4<f32>,
    camera_target: vec4<f32>,
    resolution: vec2<f32>,
    cursor_pos: vec2<f32>,
    time: f32,
    mass: f32,
    r_max_table: f32,
    num_samples: u32,
    view_mode: f32, // 0: Телескоп, 1: Сетка, 2: Шапиро, 3: Отклонение
    fov: f32,
    lang: f32,      // 0.0: RU (Русский), 1.0: EN (English)
    pad1: f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct ProfileSample {
    n: f32,
    dn_dr: f32,
    rho: f32,
    _pad: f32,
};

@group(0) @binding(1)
var<storage, read> bvp_table: array<ProfileSample>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) in_vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32(i32(in_vertex_index & 1u) * 4 - 1);
    let y = f32(i32(in_vertex_index & 2u) * 2 - 1);
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct OpticalData {
    n: f32,
    dn_dr: f32,
    rho: f32,
};

// Чтение профиля поля Theta-Psi из BVP-решателя
fn sample_bvp(r: f32) -> OpticalData {
    let num = f32(u.num_samples);
    let norm_r = clamp(r / u.r_max_table, 0.0, 0.9999);
    let index_f = norm_r * (num - 1.0);
    let i0 = u32(index_f);
    let i1 = min(i0 + 1u, u.num_samples - 1u);
    let t = fract(index_f);
    
    let s0 = bvp_table[i0];
    let s1 = bvp_table[i1];
    
    let n = mix(s0.n, s1.n, t);
    let dn_dr = mix(s0.dn_dr, s1.dn_dr, t);
    let rho = mix(s0.rho, s1.rho, t);
    
    return OpticalData(n, dn_dr, rho);
}

// Научная палитра Inferno (Астрофизический потенциальный колодец)
fn colormap_inferno(val: f32) -> vec3<f32> {
    let x = clamp(val, 0.0, 1.0);
    let r = clamp(0.0002 + x * (0.8354 + x * (4.2755 + x * (-10.457 + x * (11.082 - x * 4.735)))), 0.0, 1.0);
    let g = clamp(0.0017 + x * (-0.1197 + x * (1.916 + x * (3.606 + x * (-11.23 + x * 6.83)))), 0.0, 1.0);
    let b = clamp(0.0143 + x * (2.193 + x * (-1.354 + x * (-15.42 + x * (30.82 - x * 15.25)))), 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

// Научная палитра Turbo
fn colormap_turbo(val: f32) -> vec3<f32> {
    let x = clamp(val, 0.0, 1.0);
    let r = clamp(0.1357 + x * (4.5974 - x * (42.327 - x * (130.58 - x * (150.56 - x * 58.13)))), 0.0, 1.0);
    let g = clamp(0.0914 + x * (2.1856 + x * (4.8052 - x * (14.019 - x * (4.2109 - x * 2.7747)))), 0.0, 1.0);
    let b = clamp(0.1067 + x * (12.583 - x * (78.498 - x * (228.67 - x * (272.41 - x * 113.83)))), 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

// Ортогональная координатная сетка плоского пространства (Режим 1)
fn coordinate_grid(dir: vec3<f32>) -> vec3<f32> {
    let n_dir = normalize(dir);
    let theta = atan2(n_dir.z, n_dir.x);
    let phi = asin(clamp(n_dir.y, -1.0, 1.0));
    
    let grid_size = 12.0;
    let u_grid = abs(fract(theta * (grid_size / 6.283185) + 0.5) - 0.5);
    let v_grid = abs(fract(phi * (grid_size / 3.141592) + 0.5) - 0.5);
    
    let line_width = 0.035;
    let is_line = (u_grid < line_width) || (v_grid < line_width);
    let is_equator = abs(phi) < 0.018;
    let is_meridian = abs(theta) < 0.018 || abs(abs(theta) - 3.14159) < 0.018;
    
    if (is_equator) { return vec3<f32>(1.0, 0.25, 0.25); }
    if (is_meridian) { return vec3<f32>(0.25, 1.0, 0.25); }
    if (is_line) { return vec3<f32>(0.75, 0.75, 0.80); }
    
    let check_u = floor(theta * (grid_size / 6.283185));
    let check_v = floor(phi * (grid_size / 3.141592));
    if (((i32(check_u) + i32(check_v)) & 1) == 0) {
        return vec3<f32>(0.04, 0.04, 0.07);
    } else {
        return vec3<f32>(0.11, 0.11, 0.15);
    }
}

// Реалистичное точечное звездное поле глубокого космоса (без обрезки и без перенасыщения)
fn realistic_starfield(dir: vec3<f32>) -> vec3<f32> {
    let n_dir = normalize(dir);
    let p = n_dir * 18.0;
    let ip = floor(p);
    let fp = fract(p);
    var star_light = vec3<f32>(0.0);
    
    for (var x = -1; x <= 1; x = x + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            for (var z = -1; z <= 1; z = z + 1) {
                let offset = vec3<f32>(f32(x), f32(y), f32(z));
                let cell = ip + offset;
                let seed = fract(sin(dot(cell, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
                
                if (seed > 0.955) {
                    let jitter = vec3<f32>(
                        fract(seed * 13.13),
                        fract(seed * 37.37),
                        fract(seed * 53.53)
                    );
                    let delta = (offset + jitter) - fp;
                    let dist_sq = dot(delta, delta);
                    
                    let brightness = pow((seed - 0.955) / 0.045, 3.2) * 2.8;
                    let star_glow = brightness * exp(-dist_sq * 35.0);
                    let star_color = mix(vec3<f32>(0.85, 0.95, 1.3), vec3<f32>(1.3, 0.95, 0.7), fract(seed * 19.1));
                    star_light += star_color * star_glow;
                }
            }
        }
    }
    return star_light;
}

// ---------------------------------------------------------------------
// БИЛИНГВАЛЬНЫЙ 5x7 BITMAP ЗНАКОГЕНЕРАТОР (LATIN + КИРИЛЛИЦА В WGSL)
// ---------------------------------------------------------------------
fn get_glyph_pixel(char_code: u32, x: i32, y: i32) -> bool {
    if (x < 0 || x > 4 || y < 0 || y > 6) { return false; }
    var row: u32 = 0u;
    
    // Цифры 0-9
    if (char_code == 48u) { if (y == 0 || y == 6) { row = 14u; } else { row = 17u; } }
    else if (char_code == 49u) { if (y == 0) { row = 4u; } else if (y == 1) { row = 12u; } else if (y == 6) { row = 31u; } else { row = 4u; } }
    else if (char_code == 50u) { if (y == 0) { row = 14u; } else if (y == 1) { row = 17u; } else if (y == 2) { row = 1u; } else if (y == 3) { row = 2u; } else if (y == 4) { row = 4u; } else if (y == 5) { row = 8u; } else { row = 31u; } }
    else if (char_code == 51u) { if (y == 0 || y == 6) { row = 14u; } else if (y == 3) { row = 6u; } else if (y == 1 || y == 5) { row = 17u; } else { row = 1u; } }
    else if (char_code == 52u) { if (y == 0) { row = 2u; } else if (y == 1) { row = 6u; } else if (y == 2) { row = 10u; } else if (y == 3) { row = 18u; } else if (y == 4) { row = 31u; } else { row = 2u; } }
    else if (char_code == 53u) { if (y == 0 || y == 6) { row = 31u; } else if (y == 1) { row = 16u; } else if (y == 2) { row = 30u; } else if (y == 3) { row = 1u; } else if (y == 4) { row = 1u; } else { row = 30u; } }
    else if (char_code == 54u) { if (y == 0) { row = 14u; } else if (y == 1) { row = 16u; } else if (y == 2) { row = 30u; } else if (y == 3 || y == 4 || y == 5) { row = 17u; } else { row = 14u; } }
    else if (char_code == 55u) { if (y == 0) { row = 31u; } else if (y == 1) { row = 1u; } else if (y == 2) { row = 2u; } else if (y == 3) { row = 4u; } else if (y == 4) { row = 8u; } else { row = 8u; } }
    else if (char_code == 56u) { if (y == 0 || y == 3 || y == 6) { row = 14u; } else { row = 17u; } }
    else if (char_code == 57u) { if (y == 0 || y == 6) { row = 14u; } else if (y == 1 || y == 2) { row = 17u; } else if (y == 3) { row = 15u; } else { row = 1u; } }
    // Символы
    else if (char_code == 46u) { if (y == 6) { row = 12u; } }
    else if (char_code == 58u) { if (y == 2 || y == 5) { row = 12u; } }
    else if (char_code == 45u) { if (y == 3) { row = 14u; } }
    else if (char_code == 43u) { if (y == 3) { row = 31u; } else if (y == 1 || y == 2 || y == 4 || y == 5) { row = 4u; } }
    else if (char_code == 61u) { if (y == 2 || y == 4) { row = 31u; } }
    else if (char_code == 91u) { if (y == 0 || y == 6) { row = 14u; } else { row = 8u; } }
    else if (char_code == 93u) { if (y == 0 || y == 6) { row = 14u; } else { row = 2u; } }
    else if (char_code == 47u) { if (y == 0) { row = 1u; } else if (y == 1) { row = 2u; } else if (y == 2) { row = 4u; } else if (y == 3) { row = 8u; } else if (y == 4) { row = 16u; } }
    else if (char_code == 124u) { row = 4u; }
    else if (char_code == 37u) { if (y == 0) { row = 19u; } else if (y == 1) { row = 18u; } else if (y == 2) { row = 4u; } else if (y == 3) { row = 8u; } else if (y == 4) { row = 9u; } else if (y == 5) { row = 25u; } }
    // Латиница A-Z
    else if (char_code == 65u) { if (y == 0) { row = 14u; } else if (y == 3) { row = 31u; } else { row = 17u; } } // A
    else if (char_code == 66u) { if (y == 0 || y == 3 || y == 6) { row = 30u; } else { row = 17u; } } // B
    else if (char_code == 67u) { if (y == 0 || y == 6) { row = 14u; } else { row = 16u; } } // C
    else if (char_code == 68u) { if (y == 0 || y == 6) { row = 30u; } else { row = 17u; } } // D
    else if (char_code == 69u) { if (y == 0 || y == 3 || y == 6) { row = 31u; } else { row = 16u; } } // E
    else if (char_code == 70u) { if (y == 0 || y == 3) { row = 31u; } else { row = 16u; } } // F
    else if (char_code == 71u) { if (y == 0 || y == 6) { row = 14u; } else if (y == 3) { row = 19u; } else if (y == 4 || y == 5) { row = 17u; } else { row = 16u; } } // G
    else if (char_code == 72u) { if (y == 3) { row = 31u; } else { row = 17u; } } // H
    else if (char_code == 73u) { if (y == 0 || y == 6) { row = 31u; } else { row = 4u; } } // I
    else if (char_code == 74u) { if (y == 0) { row = 31u; } else if (y == 5) { row = 17u; } else if (y == 6) { row = 14u; } else { row = 1u; } } // J
    else if (char_code == 75u) { if (y == 0 || y == 6) { row = 17u; } else if (y == 1 || y == 5) { row = 18u; } else if (y == 2 || y == 4) { row = 20u; } else { row = 24u; } } // K
    else if (char_code == 76u) { if (y == 6) { row = 31u; } else { row = 16u; } } // L
    else if (char_code == 77u) { if (y == 0) { row = 17u; } else if (y == 1) { row = 27u; } else if (y == 2) { row = 21u; } else { row = 17u; } } // M
    else if (char_code == 78u) { if (y == 0) { row = 17u; } else if (y == 1) { row = 25u; } else if (y == 2) { row = 21u; } else if (y == 3) { row = 19u; } else { row = 17u; } } // N
    else if (char_code == 79u) { if (y == 0 || y == 6) { row = 14u; } else { row = 17u; } } // O
    else if (char_code == 80u) { if (y == 0 || y == 3) { row = 30u; } else if (y == 1 || y == 2) { row = 17u; } else { row = 16u; } } // P
    else if (char_code == 81u) { if (y == 0) { row = 14u; } else if (y == 5) { row = 19u; } else if (y == 6) { row = 13u; } else { row = 17u; } } // Q
    else if (char_code == 82u) { if (y == 0 || y == 3) { row = 30u; } else if (y == 1 || y == 2) { row = 17u; } else if (y == 4) { row = 20u; } else { row = 17u; } } // R
    else if (char_code == 83u) { if (y == 0 || y == 3 || y == 6) { row = 14u; } else if (y == 1 || y == 2) { row = 16u; } else { row = 1u; } } // S
    else if (char_code == 84u) { if (y == 0) { row = 31u; } else { row = 4u; } } // T
    else if (char_code == 85u) { if (y == 6) { row = 14u; } else { row = 17u; } } // U
    else if (char_code == 86u) { if (y == 5) { row = 10u; } else if (y == 6) { row = 4u; } else { row = 17u; } } // V
    else if (char_code == 87u) { if (y == 4) { row = 21u; } else if (y == 5) { row = 27u; } else { row = 17u; } } // W
    else if (char_code == 88u) { if (y == 0 || y == 6) { row = 17u; } else if (y == 1 || y == 5) { row = 10u; } else { row = 4u; } } // X
    else if (char_code == 89u) { if (y == 0) { row = 17u; } else if (y == 1) { row = 10u; } else if (y == 2) { row = 4u; } else { row = 4u; } } // Y
    else if (char_code == 90u) { if (y == 0 || y == 6) { row = 31u; } else if (y == 1) { row = 1u; } else if (y == 2) { row = 2u; } else if (y == 3) { row = 4u; } else if (y == 4) { row = 8u; } else { row = 16u; } } // Z
    // Кириллица (Коды 101-132)
    else if (char_code == 101u) { if (y == 0 || y == 2 || y == 6) { row = 31u; } else if (y == 1) { row = 16u; } else { row = 17u; } } // Б
    else if (char_code == 102u) { if (y == 0) { row = 31u; } else { row = 16u; } } // Г
    else if (char_code == 103u) { if (y == 0) { row = 14u; } else if (y == 4) { row = 31u; } else if (y == 5 || y == 6) { row = 17u; } else { row = 10u; } } // Д
    else if (char_code == 104u) { if (y == 3) { row = 14u; } else { row = 21u; } } // Ж
    else if (char_code == 105u) { if (y == 0 || y == 3 || y == 6) { row = 30u; } else { row = 1u; } } // З
    else if (char_code == 106u) { if (y == 0 || y == 6) { row = 17u; } else if (y == 1) { row = 17u; } else if (y == 2) { row = 19u; } else if (y == 3) { row = 21u; } else if (y == 4) { row = 25u; } else { row = 17u; } } // И
    else if (char_code == 107u) { if (y == 0) { row = 15u; } else if (y == 6) { row = 17u; } else { row = 9u; } } // Л
    else if (char_code == 108u) { if (y == 0) { row = 31u; } else { row = 17u; } } // П
    else if (char_code == 109u) { if (y == 0 || y == 1) { row = 17u; } else if (y == 2) { row = 15u; } else if (y == 5) { row = 17u; } else if (y == 6) { row = 14u; } else { row = 1u; } } // У
    else if (char_code == 110u) { if (y == 0 || y == 6) { row = 4u; } else if (y == 1 || y == 3) { row = 31u; } else { row = 21u; } } // Ф
    else if (char_code == 111u) { if (y == 4) { row = 31u; } else if (y == 5 || y == 6) { row = 1u; } else { row = 17u; } } // Ц
    else if (char_code == 112u) { if (y == 0 || y == 1 || y == 2) { row = 17u; } else if (y == 3) { row = 15u; } else { row = 1u; } } // Ч
    else if (char_code == 113u) { if (y == 6) { row = 31u; } else { row = 21u; } } // Ш
    else if (char_code == 114u) { if (y == 4) { row = 31u; } else if (y == 5 || y == 6) { row = 1u; } else { row = 21u; } } // Щ
    else if (char_code == 115u) { if (y == 3) { row = 29u; } else if (y == 0 || y == 6) { row = 17u; } else { row = 21u; } } // Ы
    else if (char_code == 116u) { if (y == 0 || y == 3 || y == 6) { row = 30u; } else if (y == 1 || y == 2) { row = 16u; } else { row = 17u; } } // Ь
    else if (char_code == 117u) { if (y == 0 || y == 6) { row = 14u; } else if (y == 3) { row = 7u; } else { row = 1u; } } // Э
    else if (char_code == 118u) { if (y == 3) { row = 31u; } else { row = 19u; } } // Ю
    else if (char_code == 119u) { if (y == 0 || y == 3) { row = 15u; } else if (y == 1 || y == 2) { row = 17u; } else if (y == 4) { row = 19u; } else { row = 17u; } } // Я
    else { return false; }
    
    let bit_idx = 4 - x;
    return ((row >> u32(bit_idx)) & 1u) == 1u;
}

fn sample_text_char(char_c: u32, origin: vec2<f32>, scale: f32, coord: vec2<f32>) -> bool {
    let rel = (coord - origin) / scale;
    let ix = i32(floor(rel.x));
    let iy = i32(floor(rel.y));
    return get_glyph_pixel(char_c, ix, iy);
}
