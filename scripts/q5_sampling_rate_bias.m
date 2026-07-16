%% Q5 - Bias of preliminary estimators under discrete sampling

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
h = 2^(-10);
Nfine = round(T/h);

f = @(t, x) -alpha*x;
g = @(t, x) sqrt(2*sigma)*ones(size(x));

%% Fine reference trajectory
dW = sqrt(h)*randn(Nfine, 1);
X_reference = euler_maruyama(f, g, X0, h, dW);

%% Estimation for different sampling intervals
Delta = 2.^(-(0:7));
num_rates = numel(Delta);

alpha_estimate = zeros(num_rates, 1);
sigma_estimate = zeros(num_rates, 1);
num_observations = zeros(num_rates, 1);

for i = 1:num_rates
    stride = round(Delta(i)/h);

    if abs(stride*h - Delta(i)) > 1e-12
        error('q5:InvalidSamplingRate', ...
            'Each sampling interval must be an integer multiple of h.');
    end

    X_obs = X_reference(1:stride:end);
    X_n = X_obs(1:end-1);
    X_np1 = X_obs(2:end);

    num_observations(i) = numel(X_n);

    sigma_estimate(i) = sum((X_np1 - X_n).^2) ...
        /(2*Delta(i)*num_observations(i));

    alpha_estimate(i) = -sum(X_n.*(X_np1 - X_n)) ...
        /(Delta(i)*sum(X_n.^2));
end

% Fixed-Delta almost-sure limits derived in the report.
alpha_limit = (1 - exp(-alpha*Delta))./Delta;
sigma_limit = sigma*(1 - exp(-alpha*Delta))./(alpha*Delta);

results = table( ...
    Delta(:), num_observations, alpha_estimate, sigma_estimate, ...
    alpha_limit(:), sigma_limit(:), ...
    'VariableNames', { ...
        'Delta', 'NumObservations', ...
        'AlphaEstimate', 'SigmaEstimate', ...
        'AlphaAsymptoticLimit', 'SigmaAsymptoticLimit'});

writetable(results, fullfile(result_dir, 'q5_sampling_rate_bias.csv'));
disp(results);

%% Plot
fig = figure('Name', 'Q5 - Sampling-rate bias');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
semilogx(Delta, alpha_estimate, 'o-', 'LineWidth', 1.8);
hold on;
semilogx(Delta, alpha_limit, ':', 'LineWidth', 1.8);
yline(alpha, '--', 'LineWidth', 1.8);
set(gca, 'XDir', 'reverse');
grid on;
xlabel('$\Delta$', 'Interpreter', 'latex');
ylabel('$\widehat{\alpha}^{\Delta}_N$', 'Interpreter', 'latex');
title('Drift estimator');
legend('Numerical estimate', 'Fixed-$\Delta$ limit', 'Exact $\alpha$', ...
    'Interpreter', 'latex', 'Location', 'best');

nexttile;
semilogx(Delta, sigma_estimate, 'o-', 'LineWidth', 1.8);
hold on;
semilogx(Delta, sigma_limit, ':', 'LineWidth', 1.8);
yline(sigma, '--', 'LineWidth', 1.8);
set(gca, 'XDir', 'reverse');
grid on;
xlabel('$\Delta$', 'Interpreter', 'latex');
ylabel('$\widehat{\sigma}^{\Delta}_N$', 'Interpreter', 'latex');
title('Diffusion estimator');
legend('Numerical estimate', 'Fixed-$\Delta$ limit', 'Exact $\sigma$', ...
    'Interpreter', 'latex', 'Location', 'best');

sgtitle('Q5 - Estimator bias as the sampling interval decreases');
save_figure(fig, fullfile(figure_dir, 'q5_sampling_rate_bias.png'));
