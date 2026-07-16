%% Q7 - Spectral drift estimator and central limit theorem

clear;
clc;
close all;
rng(0);

%% Project paths
script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
addpath(fullfile(project_root, 'src'));

figure_dir = fullfile(project_root, 'figures');
result_dir = fullfile(project_root, 'results');
if ~exist(figure_dir, 'dir'), mkdir(figure_dir); end
if ~exist(result_dir, 'dir'), mkdir(result_dir); end

%% Model parameters
alpha = 1;
sigma = 1;
X0 = 0;
T = 1e3;

f = @(t, x) -alpha*x;
g = @(t, x) sqrt(2*sigma)*ones(size(x));

%% Q7.1 - Drift estimation for different sampling intervals
h = 2^(-10);
Nfine = round(T/h);

dW = sqrt(h)*randn(Nfine, 1);
X = euler_maruyama(f, g, X0, h, dW);

Delta = 2.^(-(0:7));
alpha_estimate = zeros(size(Delta));
num_observations = zeros(size(Delta));

for i = 1:numel(Delta)
    stride = round(Delta(i)/h);

    if abs(stride*h - Delta(i)) > 1e-12
        error('q7:InvalidSamplingRate', ...
            'Each sampling interval must be an integer multiple of h.');
    end

    X_obs = X(1:stride:end);
    X_n = X_obs(1:end-1);
    X_np1 = X_obs(2:end);

    Sxx = sum(X_n.^2);
    Sxy = sum(X_n.*X_np1);

    if Sxy <= 0
        alpha_estimate(i) = NaN;
    else
        alpha_estimate(i) = -log(Sxy/Sxx)/Delta(i);
    end

    num_observations(i) = numel(X_n);
end

sampling_results = table( ...
    Delta(:), num_observations(:), alpha_estimate(:), ...
    'VariableNames', {'Delta', 'NumObservations', 'AlphaEstimate'});

writetable(sampling_results, ...
    fullfile(result_dir, 'q7_spectral_drift_estimator.csv'));
disp(sampling_results);

fig1 = figure('Name', 'Q7.1 - Spectral drift estimator');
semilogx(Delta, alpha_estimate, 's-', 'LineWidth', 2);
hold on;
yline(alpha, '--', 'LineWidth', 2);
set(gca, 'XDir', 'reverse');
grid on;
xlabel('$\Delta$', 'Interpreter', 'latex');
ylabel('$\widetilde{\alpha}^{\Delta}_N$', 'Interpreter', 'latex');
legend('Estimator', 'Exact $\alpha$', ...
    'Interpreter', 'latex', 'Location', 'best');
title('Q7.1 - Spectral drift estimator for different sampling rates');

save_figure(fig1, ...
    fullfile(figure_dir, 'q7_spectral_drift_estimator.png'));

%% Q7.2 - Central limit theorem verification
Delta_clt = 1;
Nobs = round(T/Delta_clt);
M = 1e4;
h_clt = 2^(-9);

stride_clt = round(Delta_clt/h_clt);
if abs(stride_clt*h_clt - Delta_clt) > 1e-12
    error('q7:InvalidCLTSamplingRate', ...
        'Delta_clt must be an integer multiple of h_clt.');
end

% Aggregate the Euler-Maruyama chain over one observation interval.
em_factor = 1 - alpha*h_clt;
phi_em = em_factor^stride_clt;
variance_em = 2*sigma*h_clt ...
    *(1 - em_factor^(2*stride_clt))/(1 - em_factor^2);

Sxx = zeros(M, 1);
Sxy = zeros(M, 1);
X_current = X0*ones(M, 1);

for n = 1:Nobs
    X_old = X_current;
    X_current = phi_em*X_old + sqrt(variance_em)*randn(M, 1);

    Sxx = Sxx + X_old.^2;
    Sxy = Sxy + X_old.*X_current;
end

empirical_ratio = Sxy./Sxx;
valid = empirical_ratio > 0;

alpha_clt = NaN(M, 1);
alpha_clt(valid) = -log(empirical_ratio(valid))/Delta_clt;

Z = sqrt(Nobs)*(alpha_clt(valid) - alpha);
Sigma = (exp(2*alpha*Delta_clt) - 1)/(Delta_clt^2);

clt_summary = table( ...
    sum(valid), M, 0, mean(Z), Sigma, var(Z), ...
    'VariableNames', { ...
        'NumValid', 'NumTrajectories', ...
        'TheoreticalMean', 'SampleMean', ...
        'TheoreticalVariance', 'SampleVariance'});

writetable(clt_summary, fullfile(result_dir, 'q7_clt_summary.csv'));
disp(clt_summary);

z_plot = linspace(min(Z), max(Z), 1000);
normal_density = exp(-z_plot.^2/(2*Sigma))/sqrt(2*pi*Sigma);

fig2 = figure('Name', 'Q7.2 - Central limit theorem');
histogram(Z, 60, 'Normalization', 'pdf', 'EdgeColor', 'none');
hold on;
plot(z_plot, normal_density, 'LineWidth', 2);
grid on;
xlabel('$z$', 'Interpreter', 'latex');
ylabel('Density');
legend('Empirical distribution', '$\mathcal{N}(0,\Sigma)$', ...
    'Interpreter', 'latex', 'Location', 'best');
title('Q7.2 - Central limit theorem verification');

save_figure(fig2, fullfile(figure_dir, 'q7_clt_histogram.png'));
