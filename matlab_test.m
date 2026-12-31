%% cuFFT, cuFFTDx and Kokkos CPU/GPU regression against MATLAB FFT.
% All references, DLL calls, diagnostics and plots live in this script.
% Build x64/Debug or x64/Release first; select config below.
% Optional snapshots: configure with -DGET_INTERMED_MEMORY_REGIONS=ON.
% Requires BUILD_KOKKOS_FILTER=ON. No caller-side Kokkos initialization.

run_filter_tests();

function run_filter_tests()
% Function scope ensures cleanup also runs if a check or DLL call throws.

root = fileparts(mfilename('fullpath'));
config = 'Release';  % {'Release', 'Debug'}
backends = {'cuFFT', 'cuFFTDx', 'KokkosCPU', 'KokkosGPU'};

lib = 'fourier_filter_cufftdx';

if ispc
    shared_lib = fullfile(root, 'x64', config, [lib '.dll']);
elseif isunix && ~ismac
    library_name = ['lib' lib '.so'];

    % Optionally specify an absolute CMake build directory, including one
    % outside the repository. Otherwise discover builds such as build/gcc
    % and build/clang, whose libraries are under lib/<configuration>.
    cmake_build_dir = getenv('MATLAB_TEST_BUILD_DIR');

    if ~isempty(cmake_build_dir)
        shared_lib = fullfile(cmake_build_dir, 'lib', config, library_name);
    else
        candidates = dir(fullfile(root, 'build', '**', 'lib', config, library_name));

        assert(~isempty(candidates), ...
            ['No %s library found under build/**/lib/%s. Build it first or ' ...
             'set MATLAB_TEST_BUILD_DIR to the absolute CMake build directory.'], ...
            library_name, config);
        assert(numel(candidates) == 1, ...
            ['Multiple %s builds found. Set MATLAB_TEST_BUILD_DIR to the ' ...
             'absolute CMake build directory you want to use.'], config);

        shared_lib = fullfile(candidates(1).folder, candidates(1).name);
    end
else
    error('This CUDA test supports Windows and Linux.');
end

assert(isfile(shared_lib), 'Build the requested shared library first: %s', shared_lib);

artifacts = fullfile(root, 'test_results', config, 'all_backends');

if ~isfolder(artifacts)
    mkdir(artifacts);
end

if libisloaded(lib)
    release_filter_library(lib);
end

% Expose the optional declaration to MATLAB even though its parser does not
% inherit the DLL build macros. Missing exports are reported by loadlibrary.
wrapper = fullfile(artifacts, 'matlab_api.h');
fid = fopen(wrapper, 'w');
assert(fid ~= -1, 'Cannot write MATLAB API wrapper: %s', wrapper);
header = fileread(fullfile(root, 'cuFFTDx_Fourier_Filter.h'));
header = strrep(header, '#ifdef GET_INTERMED_MEMORY_REGIONS', '#if 1');

% MATLAB boolPtr accepts only scalars. Describe the DLL's one-byte bool ABI
% as unsigned char so window arrays marshal as bytes, without conversion.
header = regexprep(header, '\<bool\>', 'unsigned char');
fprintf(fid, '%s', header);
fclose(fid);

[notfound, load_warnings] = loadlibrary(shared_lib, wrapper, 'alias', lib);
library_guard = onCleanup(@() release_filter_library(lib)); %#ok<NASGU>
available = setdiff(libfunctions(lib), notfound);
required = {'execute_filter_DBL', 'execute_filter_FLT', ...
    'execute_kokkos_filter_DBL', 'execute_kokkos_filter_FLT', ...
    'get_elapsed_time', 'cleanup_kokkos', 'cleanup'};
missing = setdiff(required, available);
assert(isempty(missing), ...
    'Missing DLL exports: %s. Rebuild with BUILD_KOKKOS_FILTER=ON.', ...
    strjoin(missing, ', '));
debug = any(strcmp(available, 'get_memory_region'));

fprintf('Shared library: %s\nDebug snapshots available: %d\n', shared_lib, debug);

n_fft = 32;
n_mesh = 1000;
n_phi = 32;
n_batch = n_mesh * n_phi;

mres = 3;
dm = 0.5;

n_warmup = 1;
n_trials = 3;

all_pass = true;
results = struct([]);
case_id = 0;
smooth_filter = true;

for backend_case = backends
    backend = backend_case{1};
    is_kokkos = startsWith(backend, 'Kokkos');
    use_dx = strcmp(backend, 'cuFFTDx');
    % The final ABI argument selects cuFFTDx for native calls, GPU for Kokkos.
    backend_flag = use_dx || strcmp(backend, 'KokkosGPU');
    check_snapshots = debug && ~is_kokkos;

for precision = {'double', 'single'}
    prec = precision{1};

    if strcmp(prec, 'double')
        func = 'execute_filter_DBL';
        ptr_type = 'doublePtr';
        bytes = 8;
        tol = 1e-12;
    else
        func = 'execute_filter_FLT';
        ptr_type = 'singlePtr';
        bytes = 4;
        tol = 2e-6;
    end
    if is_kokkos
        func = strrep(func, 'execute_filter_', 'execute_kokkos_filter_');
    end

    % Analytic Fourier coefficients. DC/Nyquist are real; negative modes
    % are conjugates. Different amplitudes/phases exercise every batch.
    b = 0:n_batch-1;
    spectrum = complex(zeros(n_fft, n_batch));
    spectrum(1, :) = n_fft * (0.3 + 0.1 * cos(0.013 * b));

    for k = 1:n_fft/2-1
        a = n_fft * exp(-0.22 * k) * (1 + 0.2 * cos(0.017 * b + k));
        spectrum(k+1, :) = a .* exp(1i * (0.031 * b + 0.37 * k));
        spectrum(n_fft-k+1, :) = conj(spectrum(k+1, :));
    end

    spectrum(n_fft/2+1, :) = n_fft * 0.03 * cos(0.019 * b);
    periodic = ifft(spectrum, [], 1);
    assert(max(abs(imag(periodic)), [], 'all') < 1e-12);
    data = cast(real(periodic), prec);

    j = (0:n_fft-1)';
    m = j;
    m(m >= n_fft/2) = m(m >= n_fft/2) - n_fft;
    
    if smooth_filter
        G = (1 - tanh((abs(m) - mres) / dm)) / (1 + tanh(mres / dm));
    else
        G = double(abs(m) <= mres);
    end
    window = 0.5 * (1 - cos(2 * pi * j / n_fft));

    for window_case = {'none', 'mixed', 'all'}
        window_mode = window_case{1};
        flags = false(n_mesh, 1);

        if strcmp(window_mode, 'mixed')
            flags(2:2:end) = true;
        end

        if strcmp(window_mode, 'all')
            flags(:) = true;
        end

        windowed = double(data);
        mask = repmat(flags, n_phi, 1);
        windowed(:, mask) = windowed(:, mask) .* window;

        transformed = fft(windowed, [], 1);
        inverse = ifft(transformed .* G, [], 1);

        for n_plane = [n_fft/2, 7]
            case_id = case_id + 1;
            label = sprintf('%s_%s_%s_plane%d', backend, prec, window_mode, n_plane);

            coeff = G .* exp(1i * m * (2 * pi * n_plane / n_fft)) / n_fft;

            % Match the exact midpoint special case in the C++ coefficients.
            if n_plane == n_fft/2
                coeff = G .* (-1).^m / n_fft;
            end

            weighted = transformed(1:n_fft/2+1, :) .* coeff(1:n_fft/2+1);
            imag_ref = imag(weighted(1, :) + weighted(end, :)).';
            ref = real(inverse(n_plane+1, :)).';

            % Destroy plans before releasing their backing buffers. Each case
            % starts clean; warmups and timed trials still reuse its plan.
            calllib(lib, 'cleanup_kokkos');
            calllib(lib, 'cleanup');
            p_in = libpointer(ptr_type, data(:));
            p_out = libpointer(ptr_type, nan(n_batch, 1, prec));
            p_window = libpointer('uint8Ptr', uint8(flags));

            args = {p_in, p_out, p_window, uint32(n_fft), uint32(n_batch), ...
                uint32(mres), cast(dm, prec), uint32(n_mesh), ...
                uint32(n_plane), uint8(smooth_filter), uint8(backend_flag)};

            for it = 1:n_warmup
                calllib(lib, func, args{:});
            end

            compute_ms = zeros(n_trials, 1);
            call_ms = zeros(n_trials, 1);
            trial_errors = zeros(n_trials, 1);
            trials_passed = true;

            for it = 1:n_trials
                p_out.Value = nan(n_batch, 1, prec);
                call_timer = tic;
                calllib(lib, func, args{:});
                call_ms(it) = toc(call_timer) * 1000;
                compute_ms(it) = calllib(lib, 'get_elapsed_time');
                trial_out = double(p_out.Value(:));
                trial_errors(it) = max(abs(trial_out - ref));
                trials_passed = trials_passed && all(isfinite(trial_out)) && ...
                    trial_errors(it) <= tol * max(1, max(abs(ref)));
            end

            out = double(p_out.Value(:));
            names = {'reconstruction'};
            actual = {out};
            expected = {ref};

            if check_snapshots
                refs = {windowed, transformed(1:n_fft/2+1, :), weighted, imag_ref};
                regions = 0:3;

                if use_dx
                    regions = 3;
                end

                for region = regions
                    count = numel(refs{region+1});
                    is_complex = region == 1 || region == 2;
                    scalar_count = count * (1 + is_complex);

                    buffer = libpointer(ptr_type, nan(scalar_count, 1, prec));
                    calllib(lib, 'get_memory_region', buffer, uint32(bytes * scalar_count), ...
                        uint32(region), uint8(strcmp(prec, 'double')));

                    raw = double(buffer.Value);

                    if is_complex
                        raw = complex(raw(1:2:end), raw(2:2:end));
                    end

                    actual{end+1} = reshape(raw, size(refs{region+1}));
                    expected{end+1} = refs{region+1};
                    names{end+1} = sprintf('region%d', region);
                end
            end

            errors = zeros(1, numel(actual));
            input_unchanged = isequal(p_in.Value(:), data(:));
            passed = trials_passed && input_unchanged;
            fprintf('\n%s (compute median %.3f ms, call median %.3f ms)\n', ...
                label, median(compute_ms), median(call_ms));
            fprintf('  All timed outputs pass: %d; input unchanged: %d\n', ...
                trials_passed, input_unchanged);

            for stage = 1:numel(actual)
                delta = actual{stage} - expected{stage};
                errors(stage) = max(abs(delta), [], 'all');
                scale = max(1, max(abs(expected{stage}), [], 'all'));

                ok = all(isfinite(actual{stage}), 'all') && errors(stage) <= tol * scale;
                passed = passed && ok;

                fprintf('  %-14s max abs %.6e, scaled %.6e, pass %d\n', ...
                    names{stage}, errors(stage), errors(stage) / scale, ok);
            end

            all_pass = all_pass && passed;
            results(case_id).label = label;
            results(case_id).backend = backend;
            results(case_id).stages = names;
            results(case_id).errors = errors;
            results(case_id).passed = passed;
            results(case_id).compute_ms = compute_ms;
            results(case_id).call_ms = call_ms;
            results(case_id).trial_errors = trial_errors;
            results(case_id).input_unchanged = input_unchanged;

            f = figure('Visible', 'off', 'Position', [100 100 1200 750]);
            tiledlayout(2, 3);

            nexttile;
            plot(j, double(data(:, 1)), 'o-');
            xlabel('Sample');
            title('Periodic input, batch 1');

            nexttile;
            plot(ref(1:100));
            hold on;
            plot(out(1:100), '--');
            legend('MATLAB', backend);
            title('Reconstruction');

            nexttile;
            plot(out - ref);
            title('Reconstruction error');
            xlabel('Batch');

            nexttile;
            bar(log10(max(errors, realmin)));
            xticks(1:numel(names));
            xticklabels(names);
            ylabel('log10 max absolute error');

            if check_snapshots && ~use_dx
                nexttile;
                plot(abs(expected{3}(:, 1)), 'o-');
                hold on;
                plot(abs(actual{3}(:, 1)), 'x--');
                title('Region 1 spectrum');
                legend('MATLAB', 'CUDA');

                nexttile;
                plot(max(abs(actual{4} - expected{4}), [], 2), 'o-');
                title('Region 2 errors by mode');
                xlabel('Stored mode');
            end

            sgtitle(strrep(label, '_', ' '));
            exportgraphics(f, fullfile(artifacts, [label '.png']));
            close(f);
        end
    end
end

end % backends

% Compute timing is CUDA events for native backends and a fenced Kokkos
% timer for Kokkos. Call timing also includes transfers and MATLAB overhead.
save(fullfile(artifacts, 'results.mat'), 'results', 'debug', 'config', ...
    'backends', 'shared_lib', 'load_warnings');

assert(all_pass, 'One or more numerical comparisons failed; see results and plots.');
fprintf('\nALL %d CASES PASSED across %d backends (debug=%d).\n', ...
    case_id, numel(backends), debug);
end

function release_filter_library(lib)
if ~libisloaded(lib)
    return;
end
exports = libfunctions(lib);
if any(strcmp(exports, 'cleanup_kokkos'))
    calllib(lib, 'cleanup_kokkos');
end
if any(strcmp(exports, 'cleanup'))
    calllib(lib, 'cleanup');
end
unloadlibrary(lib);
end
