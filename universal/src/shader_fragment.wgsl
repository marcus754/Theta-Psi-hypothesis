@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let aspect = u.resolution.x / u.resolution.y;
    let fov_rad = radians(u.fov);
    
    // КОНФОРМНАЯ АНГУЛЯРНАЯ ПРОЕКЦИЯ ТЕЛЕСКОПА (ZERO CORNER STRETCHING)
    let uv_x = in.uv.x * aspect;
    let uv_y = in.uv.y;
    let r_ang = length(vec2<f32>(uv_x, uv_y));
    let theta_angle = r_ang * (fov_rad * 0.5);
    
    let forward = normalize(u.camera_target.xyz - u.camera_pos.xyz);
    let right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    
    var initial_ray_dir: vec3<f32>;
    if (r_ang > 0.00001) {
        let sin_t = sin(theta_angle);
        let cos_t = cos(theta_angle);
        let dir_x = (uv_x / r_ang) * sin_t;
        let dir_y = (uv_y / r_ang) * sin_t;
        let dir_z = cos_t;
        initial_ray_dir = normalize(forward * dir_z + right * dir_x + up * dir_y);
    } else {
        initial_ray_dir = forward;
    }
    
    var pos = u.camera_pos.xyz;
    let r_cam = length(pos);
    let r_bound = u.r_max_table;
    
    // БЫСТРЫЙ ПЕРЕХОД ИЗ ВНЕШНЕГО ВАКУУМА К ГРАНИЦЕ ВЗАИМОДЕЙСТВИЯ (Масштаб до 2000 M)
    var enters_box = true;
    if (r_cam > r_bound) {
        let v = dot(pos, initial_ray_dir);
        let c = dot(pos, pos) - r_bound * r_bound;
        let discr = v * v - c;
        if (discr < 0.0 || v > 0.0) {
            enters_box = false;
        } else {
            let s_entry = -v - sqrt(discr);
            pos = pos + initial_ray_dir * s_entry;
        }
    }
    
    var time_delay_shapiro = 0.0;
    var max_n_encountered = 1.0;
    var final_ray_dir = initial_ray_dir;
    
    if (enters_box) {
        let opt0 = sample_bvp(length(pos));
        var mom = initial_ray_dir * opt0.n;
        max_n_encountered = opt0.n;
        
        let max_steps = 320;
        
        for (var i = 0; i < max_steps; i = i + 1) {
            let r = length(pos);
            
            // Выход луча обратно во внешний вакуум
            if (r > r_bound && dot(pos, mom) > 0.0) {
                break;
            }
            
            let d_lambda = clamp(0.022 * r + 0.005, 0.005, 0.35);
            
            let opt = sample_bvp(r);
            max_n_encountered = max(max_n_encountered, opt.n);
            
            // Сила градиента рефракции grad(n^2)/2 = n * grad(n)
            let grad = (pos / max(r, 0.0001)) * opt.dn_dr;
            let force = grad * opt.n;
            
            // Симплектическое интегрирование Верле
            pos = pos + mom * d_lambda + force * (0.5 * d_lambda * d_lambda);
            
            let next_r = length(pos);
            let next_opt = sample_bvp(next_r);
            max_n_encountered = max(max_n_encountered, next_opt.n);
            
            let next_grad = (pos / max(next_r, 0.0001)) * next_opt.dn_dr;
            let next_force = next_grad * next_opt.n;
            
            mom = mom + (force + next_force) * (0.5 * d_lambda);
            
            // Интеграл замедления времени Шапиро (docs/02_динамика/световой_и_вращательный_отклики.md)
            time_delay_shapiro += (opt.n - 1.0) * d_lambda;
        }
        final_ray_dir = normalize(mom);
    }
    
    let cos_deflect = clamp(dot(initial_ray_dir, final_ray_dir), -1.0, 1.0);
    let deflection_angle = acos(cos_deflect);
    
    // Релятивистское подавление интенсивности гравитационным красным смещением:
    // I_obs = I_emit / (1 + z)^4 = I_emit / n_max^4 (docs/04_сильное_поле/локальные_критерии_компактной_ветви.md)
    let redshift_factor = 1.0 / pow(max(max_n_encountered, 1.0), 4.0);
    
    var color = vec3<f32>(0.0);
    let mode = i32(u.view_mode + 0.1);
    
    if (mode == 0) {
        // [0] АСТРОФИЗИЧЕСКИЙ ТЕЛЕСКОП (чистая физика Ферма)
        let bg_stars = realistic_starfield(final_ray_dir);
        let raw_color = bg_stars * redshift_factor;
        
        // ACES тономаппинг
        let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
        color = clamp((raw_color * (a * raw_color + b)) / (raw_color * (c * raw_color + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
        color = pow(color, vec3<f32>(1.0 / 2.2));
    } else if (mode == 1) {
        // [1] Метрическая сетка пространства
        let bg_grid = coordinate_grid(final_ray_dir);
        color = bg_grid * redshift_factor;
    } else if (mode == 2) {
        // [2] Задержка Шапиро Delta tau в научной палитре INFERNO с топографическими изохронами
        let log_delay = log(1.0 + time_delay_shapiro) / log(1.0 + 12.0 * u.mass);
        let norm_delay = clamp(log_delay, 0.0, 1.0);
        
        var base_col = colormap_inferno(norm_delay);
        
        let num_bands = 14.0;
        let band_frac = fract(norm_delay * num_bands);
        let band_edge = abs(band_frac - 0.5);
        
        if (band_edge > 0.44) {
            base_col = mix(base_col, vec3<f32>(1.0, 1.0, 1.0), 0.85);
        } else {
            let relief = 0.88 + 0.12 * smoothstep(0.0, 0.5, band_frac);
            base_col = base_col * relief;
        }
        
        color = base_col * redshift_factor;
    } else if (mode == 3) {
        // [3] Угол отклонения луча (Turbo)
        let norm_angle = clamp(deflection_angle / 1.570796, 0.0, 1.0);
        var base_col = colormap_turbo(norm_angle);
        let contour = abs(fract(norm_angle * 12.0) - 0.5);
        if (contour < 0.06) { base_col = vec3<f32>(1.0); }
        color = base_col * redshift_factor;
    }
    
    // -----------------------------------------------------------------
    // БИЛИНГВАЛЬНЫЙ НАЭКРАННЫЙ НАУЧНЫЙ HUD
    // -----------------------------------------------------------------
    let coord = in.clip_position.xy;
    let is_ru = (u.lang < 0.5);
    
    let panel_x = 16.0;
    let panel_y = 16.0;
    let panel_w = 460.0;
    let panel_h = 62.0;
    
    if (coord.x >= panel_x && coord.x <= panel_x + panel_w && coord.y >= panel_y && coord.y <= panel_y + panel_h) {
        color = mix(color, vec3<f32>(0.02, 0.04, 0.08), 0.88);
        if (coord.x <= panel_x + 1.0 || coord.x >= panel_x + panel_w - 1.0 || coord.y <= panel_y + 1.0 || coord.y >= panel_y + panel_h - 1.0) {
            color = vec3<f32>(0.2, 0.6, 1.0);
        }
    }
    
    let text_scale = 1.6;
    let char_w = 6.0 * text_scale;
    var is_text = false;
    let t_y1 = panel_y + 12.0;
    let t_y2 = panel_y + 33.0;
    
    if (is_ru) {
        // РУССКИЙ ЯЗЫК (RU)
        if (mode == 0) {
            // [0] ТЕЛЕСКОП: ЗВЕЗДНОЕ ПОЛЕ
            let str1 = array<u32, 28>(91u, 48u, 93u, 32u, 84u, 69u, 107u, 69u, 83u, 75u, 79u, 108u, 58u, 32u, 105u, 101u, 69u, 105u, 103u, 78u, 79u, 69u, 32u, 108u, 79u, 107u, 69u, 32u);
            for (var ci = 0; ci < 28; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            // ФОТОННЫЕ КОЛЬЦА И ТЕНЬ
            let str2 = array<u32, 25>(110u, 79u, 84u, 79u, 78u, 78u, 115u, 69u, 32u, 75u, 79u, 107u, 116u, 111u, 65u, 32u, 106u, 32u, 84u, 69u, 78u, 116u, 32u, 32u, 32u);
            for (var ci = 0; ci < 25; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.85);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.85, coord)) { is_text = true; }
            }
        } else if (mode == 1) {
            // [1] МЕТРИЧЕСКАЯ СЕТКА
            let str1 = array<u32, 23>(91u, 49u, 93u, 32u, 77u, 69u, 84u, 82u, 106u, 112u, 69u, 83u, 75u, 65u, 119u, 32u, 83u, 69u, 84u, 75u, 65u, 32u, 32u);
            for (var ci = 0; ci < 23; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            // ЭКВАТОР: КРАСНЫЙ | МЕРИДИАН: ЗЕЛЕНЫЙ
            let str2 = array<u32, 33>(117u, 75u, 66u, 65u, 84u, 79u, 82u, 58u, 32u, 75u, 82u, 65u, 83u, 78u, 115u, 106u, 32u, 124u, 32u, 77u, 69u, 82u, 106u, 103u, 106u, 65u, 78u, 58u, 32u, 105u, 69u, 107u, 32u);
            for (var ci = 0; ci < 33; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.82);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.82, coord)) { is_text = true; }
            }
        } else if (mode == 2) {
            // [2] ЗАДЕРЖКА ШАПИРО
            let str1 = array<u32, 26>(91u, 50u, 93u, 32u, 105u, 65u, 103u, 69u, 82u, 104u, 75u, 65u, 32u, 113u, 65u, 108u, 106u, 82u, 79u, 32u, 40u, 68u, 84u, 65u, 85u, 41u);
            for (var ci = 0; ci < 26; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            // ШКАЛА INFERNO + ИЗОХРОНЫ: DTAU = INT(N-1)DL
            let str2 = array<u32, 33>(73u, 78u, 70u, 69u, 82u, 78u, 79u, 32u, 124u, 32u, 68u, 84u, 65u, 85u, 32u, 61u, 32u, 73u, 78u, 84u, 32u, 40u, 78u, 45u, 49u, 41u, 32u, 68u, 107u, 32u, 91u, 77u, 93u);
            for (var ci = 0; ci < 33; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.82);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.82, coord)) { is_text = true; }
            }
        } else if (mode == 3) {
            // [3] УГОЛ ОТКЛОНЕНИЯ
            let str1 = array<u32, 25>(91u, 51u, 93u, 32u, 109u, 102u, 79u, 107u, 32u, 79u, 84u, 75u, 107u, 79u, 78u, 69u, 78u, 106u, 119u, 32u, 40u, 68u, 69u, 71u, 41u);
            for (var ci = 0; ci < 25; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            // DTHETA = ACOS(P0 . P1) [ГРАД]
            let str2 = array<u32, 31>(68u, 84u, 72u, 69u, 84u, 65u, 32u, 61u, 32u, 65u, 67u, 79u, 83u, 40u, 80u, 48u, 32u, 46u, 32u, 80u, 49u, 41u, 32u, 91u, 102u, 82u, 65u, 103u, 93u, 32u, 32u);
            for (var ci = 0; ci < 31; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.82);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.82, coord)) { is_text = true; }
            }
        }
    } else {
        // ENGLISH (EN)
        if (mode == 0) {
            let str1 = array<u32, 25>(91u, 48u, 93u, 32u, 68u, 69u, 69u, 80u, 32u, 83u, 80u, 65u, 67u, 69u, 32u, 84u, 69u, 76u, 69u, 83u, 67u, 79u, 80u, 69u, 32u);
            for (var ci = 0; ci < 25; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            let str2 = array<u32, 27>(83u, 84u, 65u, 82u, 70u, 73u, 69u, 76u, 68u, 32u, 76u, 69u, 78u, 83u, 73u, 78u, 71u, 32u, 38u, 32u, 83u, 72u, 65u, 68u, 79u, 87u, 32u);
            for (var ci = 0; ci < 27; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.85);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.85, coord)) { is_text = true; }
            }
        } else if (mode == 1) {
            let str1 = array<u32, 23>(91u, 49u, 93u, 32u, 77u, 69u, 84u, 82u, 73u, 67u, 32u, 71u, 82u, 73u, 68u, 32u, 76u, 69u, 78u, 83u, 73u, 78u, 71u);
            for (var ci = 0; ci < 23; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            let str2 = array<u32, 27>(69u, 81u, 85u, 65u, 84u, 79u, 82u, 58u, 32u, 82u, 69u, 68u, 32u, 124u, 32u, 77u, 69u, 82u, 73u, 68u, 73u, 65u, 78u, 58u, 32u, 71u, 82u);
            for (var ci = 0; ci < 27; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.85);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.85, coord)) { is_text = true; }
            }
        } else if (mode == 2) {
            let str1 = array<u32, 29>(91u, 50u, 93u, 32u, 83u, 72u, 65u, 80u, 73u, 82u, 79u, 32u, 84u, 73u, 77u, 69u, 32u, 68u, 69u, 76u, 65u, 89u, 32u, 40u, 68u, 84u, 65u, 85u, 41u);
            for (var ci = 0; ci < 29; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            let str2 = array<u32, 28>(68u, 84u, 65u, 85u, 32u, 61u, 32u, 73u, 78u, 84u, 32u, 40u, 78u, 45u, 49u, 41u, 32u, 68u, 76u, 65u, 77u, 66u, 68u, 65u, 32u, 91u, 77u, 93u);
            for (var ci = 0; ci < 28; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.85);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.85, coord)) { is_text = true; }
            }
        } else if (mode == 3) {
            let str1 = array<u32, 29>(91u, 51u, 93u, 32u, 68u, 69u, 70u, 76u, 69u, 67u, 84u, 73u, 79u, 78u, 32u, 65u, 78u, 71u, 76u, 69u, 32u, 40u, 68u, 69u, 71u, 82u, 69u, 69u, 41u);
            for (var ci = 0; ci < 29; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * char_w;
                if (sample_text_char(str1[ci], vec2<f32>(cx, t_y1), text_scale, coord)) { is_text = true; }
            }
            let str2 = array<u32, 26>(68u, 84u, 72u, 69u, 84u, 65u, 32u, 61u, 32u, 65u, 67u, 79u, 83u, 40u, 80u, 48u, 32u, 46u, 32u, 80u, 49u, 41u, 32u, 91u, 68u, 69u);
            for (var ci = 0; ci < 26; ci = ci + 1) {
                let cx = panel_x + 14.0 + f32(ci) * (char_w * 0.85);
                if (sample_text_char(str2[ci], vec2<f32>(cx, t_y2), text_scale * 0.85, coord)) { is_text = true; }
            }
        }
    }
    
    if (is_text) {
        color = vec3<f32>(1.0, 0.95, 0.8);
    }
    
    // 2. Нижняя плашка цветовой шкалы (Bottom-Right Colorbar Panel)
    if (mode == 2 || mode == 3) {
        let bar_bg_x = u.resolution.x - 300.0;
        let bar_bg_y = u.resolution.y - 75.0;
        let bar_bg_w = 280.0;
        let bar_bg_h = 58.0;
        
        if (coord.x >= bar_bg_x && coord.x <= bar_bg_x + bar_bg_w && coord.y >= bar_bg_y && coord.y <= bar_bg_y + bar_bg_h) {
            color = mix(color, vec3<f32>(0.02, 0.04, 0.08), 0.88);
            if (coord.x <= bar_bg_x + 1.0 || coord.x >= bar_bg_x + bar_bg_w - 1.0 || coord.y <= bar_bg_y + 1.0 || coord.y >= bar_bg_y + bar_bg_h - 1.0) {
                color = vec3<f32>(0.2, 0.6, 1.0);
            }
        }
        
        let bar_x = bar_bg_x + 15.0;
        let bar_y = bar_bg_y + 14.0;
        let bar_w = 250.0;
        let bar_h = 16.0;
        
        if (coord.x >= bar_x && coord.x <= bar_x + bar_w && coord.y >= bar_y && coord.y <= bar_y + bar_h) {
            let t_bar = (coord.x - bar_x) / bar_w;
            if (mode == 2) {
                color = colormap_inferno(t_bar);
            } else {
                color = colormap_turbo(t_bar);
            }
            if (coord.x <= bar_x + 1.0 || coord.x >= bar_x + bar_w - 1.0 || coord.y <= bar_y + 1.0 || coord.y >= bar_y + bar_h - 1.0) {
                color = vec3<f32>(1.0);
            }
        }
        
        for (var tick_i = 0; tick_i <= 4; tick_i = tick_i + 1) {
            let tick_x = bar_x + f32(tick_i) * (bar_w * 0.25);
            if (abs(coord.x - tick_x) < 1.0 && coord.y >= bar_y - 4.0 && coord.y <= bar_y + bar_h + 4.0) {
                color = vec3<f32>(1.0);
            }
        }
        
        let lbl_y = bar_y + 22.0;
        let lbl_scale = 1.1;
        if (sample_text_char(48u, vec2<f32>(bar_x - 3.0, lbl_y), lbl_scale, coord)) { color = vec3<f32>(1.0); }
        if (sample_text_char(53u, vec2<f32>(bar_x + bar_w * 0.5 - 10.0, lbl_y), lbl_scale, coord)) { color = vec3<f32>(1.0); }
        if (sample_text_char(48u, vec2<f32>(bar_x + bar_w * 0.5 - 3.0, lbl_y), lbl_scale, coord)) { color = vec3<f32>(1.0); }
        if (sample_text_char(37u, vec2<f32>(bar_x + bar_w * 0.5 + 4.0, lbl_y), lbl_scale, coord)) { color = vec3<f32>(1.0); }
        if (sample_text_char(77u, vec2<f32>(bar_x + bar_w - 20.0, lbl_y), lbl_scale, coord)) { color = vec3<f32>(1.0); }
        if (sample_text_char(65u, vec2<f32>(bar_x + bar_w - 12.0, lbl_y), lbl_scale, coord)) { color = vec3<f32>(1.0); }
        if (sample_text_char(88u, vec2<f32>(bar_x + bar_w - 4.0, lbl_y), lbl_scale, coord)) { color = vec3<f32>(1.0); }
    }
    
    // Голубой измерительный прицел под курсором
    let mouse_px = vec2<f32>(u.cursor_pos.x * u.resolution.x, u.cursor_pos.y * u.resolution.y);
    let dist_to_mouse = length(coord - mouse_px);
    if (dist_to_mouse < 7.0 && (abs(coord.x - mouse_px.x) < 1.0 || abs(coord.y - mouse_px.y) < 1.0)) {
        color = vec3<f32>(0.2, 1.0, 1.0);
    }
    
    return vec4<f32>(color, 1.0);
}
