%% Configuration

lib = 'fourier_filter_cufftdx';

if ~libisloaded(lib)
    loadlibrary(['C:\Users\Tom\src\fourier_filter_cufftdx\',lib '.dll'], 'cuFFTDx_Fourier_Filter.h');
end

rng(42);

n_fft   = 32;
n_mesh  = 1000;
n_phi   = 32;
n_batch = n_mesh*n_phi;

mres    = 3;
dm      = 0.5;
n_plane = n_fft/2;       % Zero-based reconstruction index

prec    = 'double';     % 'single' or 'double'
use_dx  = true;        % Enable once cuFFTDx compiles

n_warmup = 3;
n_trials = 10;


%% Generate test data

% Data layout: [FFT sample, mesh point, toroidal plane]
data = randn(n_fft, n_mesh, n_phi, prec);

% Randomly enable windowing for half the mesh points
do_window = rand(n_mesh,1) > 0.5;
%do_window = false(n_mesh,1);


%% MATLAB reference implementation

j = (0:n_fft-1)';

% Periodic Hann window
window = 0.5*(1-cos(2*pi*j/n_fft));

% Signed Fourier mode numbers
m = j;
m(m >= ceil(n_fft/2)) = ...
    m(m >= ceil(n_fft/2)) - n_fft;

% Fourier filter
G = (1-tanh((abs(m)-mres)/dm)) ...
    ./ (1+tanh(mres/dm));

% Window the appropriate mesh points
data_ref = double(data);

data_ref(:,do_window,:) = ...
    data_ref(:,do_window,:) .* window;

% Forward FFT
data_fft = fft(data_ref, [], 1);

% Filter in Fourier space
data_fft = data_fft .* G;

% Full inverse FFT
data_ref = ifft(data_fft, [], 1);

% Extract the desired reconstruction plane
% +1 converts C++ zero-based indexing to MATLAB indexing
ref = reshape(data_ref(n_plane+1,:,:), n_mesh, n_phi);


%% Prepare DLL arguments

switch prec
    case 'double'
        func = 'execute_filter_DBL';
        ptr_type = 'doublePtr';

    case 'single'
        func = 'execute_filter_FLT';
        ptr_type = 'singlePtr';
end

p_in       = libpointer(ptr_type, data(:));
p_out      = libpointer(ptr_type, zeros(n_batch,1,prec));
p_out_imag = libpointer(ptr_type, zeros(n_batch,1,prec));

p_window = libpointer('uint8Ptr', uint8(do_window));

args = {
    p_in, ...
    p_out, ...
    p_out_imag, ...
    p_window, ...
    uint32(n_fft), ...
    uint32(n_batch), ...
    uint32(mres), ...
    cast(dm,prec), ...
    uint32(n_mesh), ...
    uint32(n_plane), ...
    uint8(use_dx)
};


%% Execute warmup iterations

for i = 1:n_warmup
    calllib(lib, func, args{:});
end


%% Execute timed iterations

gpu_ms  = zeros(n_trials,1);
host_ms = zeros(n_trials,1);

for i = 1:n_trials

    t = tic;

    calllib(lib, func, args{:});

    host_ms(i) = 1000*toc(t);

    gpu_ms(i) = calllib(lib, 'get_elapsed_time');

end


%% Retrieve results

out      = reshape(p_out.Value, n_mesh, n_phi);
out_imag = reshape(p_out_imag.Value, n_mesh, n_phi);

err = double(out) - real(ref);


% Reference without windowing
ref0 = ifft(fft(double(data), [], 1).*G, [], 1);
ref0 = reshape(ref0(n_plane+1,:,:), n_mesh,n_phi);

% Reference with windowing everywhere
ref1 = ifft(fft(double(data).*window, [], 1).*G, [], 1);
ref1 = reshape(ref1(n_plane+1,:,:), n_mesh,n_phi);

% Error relative to both possible references
e0 = abs(double(out) - real(ref0));
e1 = abs(double(out) - real(ref1));

% Infer which windowing behavior CUDA actually used
window_detected = e1 < e0;
window_expected = repmat(do_window(:),1,n_phi);

fprintf('Window flag agreement: %.2f%%\n', ...
    100*mean(window_detected(:) == window_expected(:)));

fprintf('Actually windowed: %.2f%%\n', ...
    100*mean(window_detected(:)));

fprintf('Error against best matching reference: %.6e\n', ...
    max(min(e0,e1),[],'all'));

figure;
tiledlayout(1,3);

nexttile;
imagesc(window_expected);
title('Expected window flags');

nexttile;
imagesc(window_detected);
title('Detected window flags');

nexttile;
imagesc(window_expected ~= window_detected);
title('Incorrect flags');


%% Numerical validation

max_abs_err = max(abs(err(:)));

rms_err = sqrt(mean(err(:).^2));

rel_l2_err = norm(err(:)) / norm(ref(:));

max_imag = max(abs(out_imag(:)));

fprintf('\nNumerical accuracy:\n');
fprintf('  Max absolute error:   %.6e\n', max_abs_err);
fprintf('  RMS error:            %.6e\n', rms_err);
fprintf('  Relative L2 error:    %.6e\n', rel_l2_err);
fprintf('  Max imaginary output: %.6e\n', max_imag);

err_win = err(do_window,:);
err_nowin = err(~do_window,:);

fprintf('  Windowed RMS error:   %.6e\n', ...
    sqrt(mean(err_win(:).^2)));

fprintf('  Unwindowed RMS error: %.6e\n', ...
    sqrt(mean(err_nowin(:).^2)));

figure;
plot(sqrt(mean(err.^2,1)), 'o-');
xlabel('Toroidal plane');
ylabel('RMS error');


%% Performance results

fprintf('\nPerformance:\n');
fprintf('  Precision:            %s\n', prec);
fprintf('  FFT size:             %d\n', n_fft);
fprintf('  Number of FFTs:       %d\n', n_batch);
fprintf('  cuFFTDx enabled:      %d\n', use_dx);

fprintf('  GPU median time:      %.4f ms\n', median(gpu_ms));
fprintf('  GPU minimum time:     %.4f ms\n', min(gpu_ms));
fprintf('  GPU standard dev:     %.4f ms\n', std(gpu_ms));
fprintf('  Host median time:     %.4f ms\n', median(host_ms));

fprintf('  FFT throughput:       %.3f million FFT/s\n', ...
    n_batch / (median(gpu_ms)*1e3));


%% Pass/fail

switch prec
    case 'double'
        tol = 1e-12;
    case 'single'
        tol = 1e-6;
end

if rel_l2_err < tol && max_imag < tol
    fprintf('\nTEST PASSED\n');
else
    fprintf('\nTEST FAILED\n');
end


%% Visualization

figure;

tiledlayout(2,2);

nexttile;
plot(real(ref(:,1)));
hold on;
plot(out(:,1),'--');
legend('MATLAB','CUDA');
title('Reconstructed signal');

nexttile;
plot(err(:,1));
title('Reconstruction error');

nexttile;
histogram(err(:),100);
title('Error distribution');

nexttile;
plot(gpu_ms,'o-');
hold on;
plot(host_ms,'o-');
legend('GPU','End-to-end');
xlabel('Trial');
ylabel('Time (ms)');
title('Execution time');


%% Cleanup (uncomment when finished)

% calllib(lib, 'cleanup');
% unloadlibrary(lib);