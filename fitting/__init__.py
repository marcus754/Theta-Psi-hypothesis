"""Исторический слой подбора параметров прежней модели Θ–Ψ.

Численный подбор нельзя переносить на единое действие до вывода наблюдаемого
космологического масштаба из пространственного блока Θ. Пакет сохранён для
воспроизводимости. Его прежняя роль:
- load observational inputs;
- request predictions from the kernel through stable interfaces;
- assemble likelihoods, bridge relations and sampling utilities.

Key modules:
- `core_api`: single access layer to the physical kernel;
- `model`: background observables from the FRW module;
- `likelihoods*`: likelihood assembly;
- `run_mcmc`: parameter inference and joint-fit orchestration.
"""
