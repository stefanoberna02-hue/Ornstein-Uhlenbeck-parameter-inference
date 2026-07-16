%% Q2 - Invariant measure of the Ornstein-Uhlenbeck process
% The final-time law of the Euler-Maruyama chain is sampled directly from
% its aggregated Gaussian transition. This is distributionally equivalent
% to performing every fine Euler-Maruyama step, but avoids storing or
% iterating over M complete trajectories.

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

%% Model and experiment parameters
alpha = 1;
sigma = 1;
X0 = 0;

T = 1e3;
h = 2^(-9);
M = 1e4;
N = round(T/h);

%% Aggregated Euler-Maruyama transition
% One EM step is X_{k+1} = phi_h X_k + sqrt(2 sigma h) xi_k.
phi_h = 1 - alpha*h;

mean_T = phi_h^N*X0;
variance_T = 2*sigma*h*(1 - phi_h^(2*N))/(1 - phi_h^2);

X_T = mean_T + sqrt(variance_T)*randn(M, 1);

%% Continuous invariant density
rho_inf = @(x) sqrt(alpha/(2*pi*sigma)) ...
    .* exp(-alpha*x.^2/(2*sigma));

%% Plot
fig = figure('Name', 'Q2 - Invariant measure verification');
histogram(X_T, 80, ...
    'Normalization', 'pdf', ...
    'EdgeColor', 'none', ...
    'FaceAlpha', 0.75);
hold on;

x_plot = linspace(min(X_T) - 0.5, max(X_T) + 0.5, 1000);
plot(x_plot, rho_inf(x_plot), 'LineWidth', 2);

grid on;
xlabel('$x$', 'Interpreter', 'latex');
ylabel('$\rho(x)$', 'Interpreter', 'latex');
legend('Euler-Maruyama samples', 'Invariant density $\rho_\infty$', ...
    'Interpreter', 'latex', 'Location', 'best');
title({'Q2 - Invariant measure verification', ...
    '$\alpha=1,\;\sigma=1,\;T=10^3,\;h=2^{-9},\;M=10^4$'}, ...
    'Interpreter', 'latex');

save_figure(fig, fullfile(figure_dir, 'q2_invariant_measure.png'));

%% Numerical summary
summary = table( ...
    0, mean(X_T), sigma/alpha, var(X_T), ...
    'VariableNames', { ...
        'TheoreticalMean', 'SampleMean', ...
        'TheoreticalVariance', 'SampleVariance'});

writetable(summary, fullfile(result_dir, 'q2_invariant_measure_summary.csv'));
disp(summary);
