use super::*;

impl GpuState {
    pub(super) async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();

        let surface = instance.create_surface(window.clone()).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("Не удалось обнаружить совместимый GPU адаптер!");

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("Не удалось инициализировать логическое устройство WGPU!");

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .unwrap();
        config.format = surface_format;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Прежняя визуализация"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../shader.wgsl"),
                    include_str!("../shader_fragment.wgsl")
                )
                .into(),
            ),
        });

        let cam_dist: f32 = 25.0;
        let cam_yaw: f32 = 0.0;
        let cam_pitch: f32 = 0.0;
        let mass = 1.0;

        let bvp_solver = BvpSolver::new(FieldParameters::default());
        let solved_profile = bvp_solver.solve_for_mass(mass);

        let uniforms = Uniforms {
            camera_pos: [0.0, 0.0, -cam_dist, 1.0],
            camera_target: [0.0, 0.0, 0.0, 1.0],
            resolution: [size.width as f32, size.height as f32],
            cursor_pos: [0.5, 0.5],
            time: 0.0,
            mass: mass as f32,
            r_max_table: R_MAX as f32,
            num_samples: TABLE_SIZE as u32,
            view_mode: 0.0, // По умолчанию: Режим 0 (Астрономический телескоп)
            fov: 55.0,
            lang: 0.0, // По умолчанию: Русский язык (0.0 = RU, 1.0 = EN)
            pad1: 0.0,
        };

        use wgpu::util::DeviceExt;
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Uniform Buffer"),
            contents: bytemuck::cast_slice(&[uniforms]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let table_data = Self::build_table_data(&solved_profile);
        let table_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BVP Table Storage Buffer"),
            contents: bytemuck::cast_slice(&table_data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Main Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Main Bind Group"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buffer.as_entire_binding(),
                },
            ],
            layout: &bind_group_layout,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Scientific Render Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            cache: None,
            multiview_mask: None,
        });

        let state = Self {
            window,
            device,
            queue,
            surface,
            config,
            render_pipeline,
            uniform_buffer,
            table_buffer,
            bind_group,
            uniforms,
            bvp_solver,
            solved_profile,
            start_time: Instant::now(),
            fps_last_time: Instant::now(),
            fps_counter: 0,
            cam_dist,
            cam_yaw,
            cam_pitch,
            is_dragging: false,
            last_mouse: (0.0, 0.0),
        };
        Self::print_mode_legend(0, true);
        state
    }
}
