% Generador optimizado de Dataset S2S (Ultrasonido)
% Autor: Alejandro Alvaro Untiveros Parra 
% Requisitos: k-Wave Toolbox. (Parallel Computing Toolbox opcional).
% -------------------------------------------------------------------------
clear; close all; clc;

% ----------------------------- CONFIG -----------------------------------
% Parámetros del dataset (ajusta según recursos)
num_imagenes    = 400;        % tamaño del dataset (ajusta a 200/300/500 según HDD/tiempo)
output_dir      = 'Dataset_S2S_Final_opt';
use_parallel    = false;      % true si quieres usar parfor (requiere Parallel Toolbox)
reproducible    = false;      % true para fijar semilla (solo para debug/reproducibilidad)

% Física / Grid
Nx = 512; Ny = 256;
dx = 0.1e-3; dy = 0.1e-3;
c0 = 1540; rho0 = 1000;

% Transductor / tiempo / señal
sensor_idx = 20;
angles = [0, 5];
source_freq = 3.5e6;
cfl = 0.3;

% Lesiones / speckle
speckle_min = 0.05; speckle_max = 0.15;
r_min = 15; r_max = 45;           % radios permitidos
min_center_margin_x = 80;         % margen axial mínimo desde top/bottom
min_center_margin_y = 40;         % margen lateral
min_separation_extra = 12;        % separación extra entre centros

% Guardado GT: se guardan 2 versiones:
%  - gt_label (0,1,2) para ML
%  - gt_vis (0,127,255) para inspección visual
save_visual_gt = true;

% Opciones internas
use_gpu = false;
data_cast = 'single';

% -------------------------- PREPARAR SALIDA ------------------------------
if ~exist(output_dir, 'dir'), mkdir(output_dir); end
if ~exist(fullfile(output_dir, 'Input'), 'dir'), mkdir(fullfile(output_dir, 'Input')); end
if ~exist(fullfile(output_dir, 'Target'), 'dir'), mkdir(fullfile(output_dir, 'Target')); end
if ~exist(fullfile(output_dir, 'GroundTruth'), 'dir'), mkdir(fullfile(output_dir, 'GroundTruth')); end
if ~exist(fullfile(output_dir, 'GroundTruth_visual'), 'dir') && save_visual_gt
    mkdir(fullfile(output_dir, 'GroundTruth_visual'));
end

% -------------------------- OPCIONES REPRO -------------------------------
if reproducible
    rng(42);
    fprintf('Modo reproducible: semilla fija.\n');
end

% -------------------------- DETECCIÓN GPU --------------------------------
try
    gpu_dev = gpuDevice;
    if ~isempty(gpu_dev) && gpu_dev.DeviceSupported
        use_gpu = true;
        data_cast = 'gpuArray-single';
        fprintf('GPU detectada: %s | Memoria disponible: %.2f GB\n', gpu_dev.Name, gpu_dev.AvailableMemory/1e9);
    else
        use_gpu = false;
        data_cast = 'single';
        fprintf('GPU presente pero no soportada/compatible, usando CPU.\n');
    end
catch ME
    use_gpu = false;
    data_cast = 'single';
    fprintf('No se detectó GPU o error: %s\nUsando CPU (single precision).\n', ME.message);
end

% -------------------------- GRID & MEDIUM -------------------------------
kgrid = kWaveGrid(Nx, dx, Ny, dy);
medium.alpha_coeff = 0.5;
medium.alpha_power = 1.5;
medium.sound_speed = c0;

% sensor
sensor.mask = zeros(Nx, Ny);
sensor.mask(sensor_idx, :) = 1;
sensor_y_pos = kgrid.y_vec;

% tiempo y fuente
t_end = 2.2 * (Nx * dx) / c0;
kgrid.makeTime(c0, cfl, t_end);
tone_burst = toneBurst(1/kgrid.dt, source_freq, 3);

fprintf('Iniciando generación: %d imágenes | Grid %dx%d | GPU: %d\n', num_imagenes, Nx, Ny, use_gpu);

% -------------------------- BUCLE PRINCIPAL ------------------------------
t_start_total = tic;

% Decide si usar parfor
if use_parallel
    % Intentar abrir pool si no existe
    try
        poolobj = gcp('nocreate');
        if isempty(poolobj)
            parpool; % default
        end
    catch
        warning('No se pudo iniciar pool paralelo. Continuando en serie.');
        use_parallel = false;
    end
end

% Usamos for para evitar conflictos con k-Wave y GPU; si el usuario fuerza parfor,
% la seccion se adaptaría, pero se deja por defecto en for.
for idx_img = 1:num_imagenes
    t_iter = tic;
    if idx_img > 1
        t_now = toc(t_start_total);
        avg_per_img = t_now / (idx_img-1);
        est_total = avg_per_img * num_imagenes;
        est_remaining = est_total - t_now;

        fprintf('[%4d/%d] Tiempo transcurrido: %.1f min | Est. faltante: %.1f min | Total estimado: %.1f min\n', ...
            idx_img, num_imagenes, t_now/60, est_remaining/60, est_total/60);
    end
    % ----------------- A. GENERAR PHANTOM -------------------------------
    medium.density = rho0 * ones(Nx, Ny);
    
    % Speckle variable
    speckle_intensity = speckle_min + (speckle_max - speckle_min) * rand();
    perturbation = (rand(Nx, Ny) - 0.5) * speckle_intensity;
    
    % Quiste
    cx_c = randi([min_center_margin_x, Nx - min_center_margin_x]);
    cy_c = randi([min_center_margin_y, Ny - min_center_margin_y]);
    r_c = randi([r_min, r_max]);
    mask_cyst = createDiscMask(Nx, Ny, cx_c, cy_c, r_c);
    
    % Tumor
    cx_t = randi([min_center_margin_x, Nx - min_center_margin_x]);
    cy_t = randi([min_center_margin_y, Ny - min_center_margin_y]);
    r_t = randi([r_min, r_max]);
    
    % Evitar solapamiento (umbral más estricto para evitar mezclas)
    dist_centers = sqrt((cx_c - cx_t)^2 + (cy_c - cy_t)^2);
    if dist_centers > (r_c + r_t + min_separation_extra)
        mask_tumor = createDiscMask(Nx, Ny, cx_t, cy_t, r_t);
    else
        % Si se solapan demasiado, con probabilidad 0.5 mover tumor; sino descartarlo
        if rand() < 0.5
            % Intentar reposicionar tumor 3 veces
            placed = false;
            for attempt = 1:3
                cx_t = randi([min_center_margin_x, Nx - min_center_margin_x]);
                cy_t = randi([min_center_margin_y, Ny - min_center_margin_y]);
                r_t = randi([r_min, r_max]);
                dist_centers = sqrt((cx_c - cx_t)^2 + (cy_c - cy_t)^2);
                if dist_centers > (r_c + r_t + min_separation_extra)
                    mask_tumor = createDiscMask(Nx, Ny, cx_t, cy_t, r_t);
                    placed = true;
                    break;
                end
            end
            if ~placed
                mask_tumor = zeros(Nx, Ny);
            end
        else
            mask_tumor = zeros(Nx, Ny);
        end
    end
    
    % Aplicar propiedades físicas:
    % Quiste: sin dispersores (silencio relativo)
    perturbation(mask_cyst == 1) = 0;
    
    % Tumor: contraste variable entre 4 y 6 (más realista)
    tumor_contrast = 4 + 2 * rand();
    perturbation(mask_tumor == 1) = perturbation(mask_tumor == 1) * tumor_contrast;
    
    % Asignar densidad final
    medium.density = rho0 * (1 + perturbation);
    
    % Ground truth (etiquetas)
    gt_label = zeros(Nx, Ny, 'uint8');
    gt_label(mask_cyst == 1) = 1;
    gt_label(mask_tumor == 1) = 2;
    
    % Visual GT para inspección
    gt_vis = uint8(gt_label); % 0,1,2
    gt_vis(gt_vis == 1) = 127; 
    gt_vis(gt_vis == 2) = 255;
    
    % ----------------- B. SIMULACIÓN S2S -------------------------------
    images_pair = cell(1, length(angles));
    for iang = 1:length(angles)
        theta = angles(iang);
        
        % Steering delays
        delays = (sensor_y_pos * sind(theta)) / c0;
        delays = delays - min(delays);
        delay_idx = round(delays / kgrid.dt);
        
        % Fuente matricial
        source.p_mask = sensor.mask;
        source.p = zeros(Ny, kgrid.Nt);
        for el = 1:Ny
            s_idx = delay_idx(el) + 1;
            e_idx = s_idx + length(tone_burst) - 1;
            if e_idx <= kgrid.Nt
                source.p(el, s_idx:e_idx) = tone_burst;
            end
        end
        
        % Ejecutar k-Wave
        try
            sensor_data = kspaceFirstOrder2D(kgrid, medium, source, sensor, ...
                'PMLInside', false, 'PlotSim', false, 'PlotPML', false, ...
                'DataCast', data_cast);
        catch ME
            % Intentar sin GPU si falla por alguna razón
            warning('k-Wave fallo con DataCast=%s. Reintentando con CPU. Error: %s', data_cast, ME.message);
            sensor_data = kspaceFirstOrder2D(kgrid, medium, source, sensor, ...
                'PMLInside', false, 'PlotSim', false, 'PlotPML', false, ...
                'DataCast', 'single');
        end
        
        % Traer a CPU para DAS (si viene de GPU)
        if use_gpu
            rf_cpu = gather(double(sensor_data));
        else
            rf_cpu = double(sensor_data);
        end
        
        % Beamforming DAS optimizado (submuestreo Rx x2)
        img_bf = das_beamformer_fast(rf_cpu, kgrid, c0, theta, sensor_idx, dx, sensor_y_pos);
        
        % Envelope & log compresión
        env = abs(hilbert(img_bf));
        env = env / max(env(:) + eps);
        img_log = 20 * log10(env + 1e-12);
        
        % Normalización y conversión a 8-bit (rango -60 a 0 dB)
        img_norm = mat2gray(img_log, [-60 0]);
        images_pair{iang} = im2uint8(img_norm);
    end
    
    % ----------------- C. GUARDADO -------------------------------
    fname = sprintf('img_%04d.png', idx_img);
    imwrite(images_pair{1}, fullfile(output_dir, 'Input', fname));
    imwrite(images_pair{2}, fullfile(output_dir, 'Target', fname));
    
    % Guardar GT para ML (0,1,2)
    save(fullfile(output_dir, 'GroundTruth', sprintf('gt_%04d.mat', idx_img)), 'gt_label');
    % También guardar visual GT (PNG) para inspección
    if save_visual_gt
        imwrite(gt_vis, fullfile(output_dir, 'GroundTruth_visual', fname));
    end
    
    % Reporte
    t_iter_elapsed = toc(t_iter);
    if mod(idx_img, 10) == 0 || idx_img == 1
        t_elapsed_total = toc(t_start_total);
        fprintf('Progreso: %4d/%d | Tiempo iter: %.1f s | Total: %.1f min\n', ...
            idx_img, num_imagenes, t_iter_elapsed, t_elapsed_total/60);
    end
end

total_elapsed = toc(t_start_total);
fprintf('--- PROCESO FINALIZADO: %d imágenes generadas en %.1f min ---\n', num_imagenes, total_elapsed/60);
fprintf('Salida en: %s\n', fullfile(pwd, output_dir));

% ===================== FUNCIONES LOCALES ================================
function img = das_beamformer_fast(rf_data, kgrid, c0, theta, x_sens_idx, dx, sensor_y)
    % DAS beamformer vectorizado (submuestreo Rx x2)
    % rf_data: [Ny x Nt]
    % kgrid: kWaveGrid
    % sensor_y: vector lateral de posiciones de elemento
    
    % Zona de imagen (ROI debajo del sensor)
    depth_axis = ((x_sens_idx:kgrid.Nx) - x_sens_idx) * dx; % [m]
    [X_mesh, Z_mesh] = meshgrid(kgrid.y_vec, depth_axis); % X lateral, Z profundidad
    img = zeros(size(Z_mesh));
    Nt = size(rf_data, 2);
    
    % Tiempo de transmisión (onda plana)
    t_tx = (Z_mesh * cosd(theta) + X_mesh * sind(theta)) / c0;
    
    % Loop Rx (submuestreo cada 2 elementos)
    rx_indices = 1:2:length(sensor_y);
    for rx = rx_indices
        pos_rx = sensor_y(rx);
        dist_rx = sqrt(Z_mesh.^2 + (X_mesh - pos_rx).^2);
        t_rx = dist_rx / c0;
        t_total = t_tx + t_rx;
        idx = round(t_total / kgrid.dt);
        
        % Mask de índices válidos
        mask = (idx >= 1) & (idx <= Nt);
        trace = rf_data(rx, :);
        
        % Evitar indexing fuera de rango con vector lógica
        contribution = zeros(size(img));
        valid_idx = idx(mask);
        if ~isempty(valid_idx)
            contribution(mask) = trace(valid_idx);
            img = img + contribution;
        end
    end
end

% createDiscMask: crea una máscara disco (si no está en path de k-Wave)
function m = createDiscMask(Nx, Ny, cx, cy, r)
    [X, Y] = meshgrid(1:Ny, 1:Nx);
    d2 = (X - cy).^2 + (Y - cx).^2;
    m = d2 <= r^2;
end
