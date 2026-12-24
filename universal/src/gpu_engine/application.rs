use super::*;

pub struct App {
    state: Option<GpuState>,
}

impl App {
    pub fn new() -> Self {
        Self { state: None }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let window_attributes = Window::default_attributes()
                .with_title("THETA-PSI: Научный анализатор рефракционной гравитации")
                .with_inner_size(winit::dpi::LogicalSize::new(1024, 576));

            let window = Arc::new(event_loop.create_window(window_attributes).unwrap());
            let state = pollster::block_on(GpuState::new(window));
            self.state = Some(state);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let state = match self.state.as_mut() {
            Some(s) => s,
            None => return,
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size),
            WindowEvent::RedrawRequested => {
                state.render();
                state.window.request_redraw();
            }
            WindowEvent::MouseInput {
                state: m_state,
                button: MouseButton::Left,
                ..
            } => {
                state.is_dragging = m_state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let w = state.config.width as f64;
                let h = state.config.height as f64;
                state.uniforms.cursor_pos = [(position.x / w) as f32, (position.y / h) as f32];

                if state.is_dragging {
                    let dx = (position.x - state.last_mouse.0) as f32;
                    let dy = (position.y - state.last_mouse.1) as f32;

                    state.cam_yaw += dx * 0.008;
                    state.cam_pitch = (state.cam_pitch + dy * 0.008).clamp(-1.4, 1.4);
                }
                state.last_mouse = (position.x, position.y);
                state.window.request_redraw();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => (p.y / 50.0) as f32,
                };
                let factor = (1.0 - scroll * 0.10).clamp(0.5, 2.0);
                state.uniforms.fov = (state.uniforms.fov * factor).clamp(0.5, 110.0);
                state.window.request_redraw();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match key {
                KeyCode::Escape => event_loop.exit(),
                KeyCode::KeyL => {
                    // Переключение языка (RU <-> EN)
                    state.uniforms.lang = if state.uniforms.lang < 0.5 { 1.0 } else { 0.0 };
                    let is_ru = state.uniforms.lang < 0.5;
                    GpuState::print_mode_legend(state.uniforms.view_mode as u32, is_ru);
                    state.window.request_redraw();
                }
                KeyCode::Tab => {
                    state.uniforms.view_mode = (state.uniforms.view_mode + 1.0) % 4.0;
                    GpuState::print_mode_legend(
                        state.uniforms.view_mode as u32,
                        state.uniforms.lang < 0.5,
                    );
                    state.window.request_redraw();
                }
                KeyCode::Digit0 => {
                    state.uniforms.view_mode = 0.0;
                    GpuState::print_mode_legend(0, state.uniforms.lang < 0.5);
                    state.window.request_redraw();
                }
                KeyCode::Digit1 => {
                    state.uniforms.view_mode = 1.0;
                    GpuState::print_mode_legend(1, state.uniforms.lang < 0.5);
                    state.window.request_redraw();
                }
                KeyCode::Digit2 => {
                    state.uniforms.view_mode = 2.0;
                    GpuState::print_mode_legend(2, state.uniforms.lang < 0.5);
                    state.window.request_redraw();
                }
                KeyCode::Digit3 => {
                    state.uniforms.view_mode = 3.0;
                    GpuState::print_mode_legend(3, state.uniforms.lang < 0.5);
                    state.window.request_redraw();
                }
                KeyCode::KeyW | KeyCode::ArrowUp => {
                    state.uniforms.fov = (state.uniforms.fov * 0.90).max(0.5);
                    state.window.request_redraw();
                }
                KeyCode::KeyS | KeyCode::ArrowDown => {
                    state.uniforms.fov = (state.uniforms.fov * 1.10).min(110.0);
                    state.window.request_redraw();
                }
                KeyCode::KeyA | KeyCode::ArrowLeft => {
                    state.cam_yaw -= 0.05;
                    state.window.request_redraw();
                }
                KeyCode::KeyD | KeyCode::ArrowRight => {
                    state.cam_yaw += 0.05;
                    state.window.request_redraw();
                }
                KeyCode::BracketLeft | KeyCode::PageDown => {
                    state.cam_dist = (state.cam_dist * 0.88).max(2.5);
                    state.window.request_redraw();
                }
                KeyCode::BracketRight | KeyCode::PageUp => {
                    state.cam_dist = (state.cam_dist * 1.14).min(2000.0);
                    state.window.request_redraw();
                }
                KeyCode::Equal => {
                    let new_m = (state.uniforms.mass as f64 + 0.2).min(10.0);
                    state.update_mass(new_m);
                    state.window.request_redraw();
                }
                KeyCode::Minus => {
                    let new_m = (state.uniforms.mass as f64 - 0.2).max(0.2);
                    state.update_mass(new_m);
                    state.window.request_redraw();
                }
                _ => {}
            },
            _ => {}
        }
    }
}

pub fn run_gpu_app() {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app).unwrap();
}
