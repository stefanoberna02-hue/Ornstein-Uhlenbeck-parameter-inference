clear; clc; close all;

rng(2022);

%% Folder for saving plots

% Path of this script, not the path from which MATLAB is launched
script_path = mfilename('fullpath');

if isempty(script_path)
    script_folder = pwd;
else
    script_folder = fileparts(script_path);
end

plot_folder = fullfile(script_folder, 'plots');

if ~exist(plot_folder, 'dir')
    mkdir(plot_folder);
end

%% Data

alpha = 1;
sigma = 1;
X0 = 0;

T = 1e3;

%% ------------------------------------------------------------
%  Q7 - 1
%  One long trajectory, different Deltas
% ------------------------------------------------------------

h = 2^(-10);
Nfine = round(T/h);

f = @(t, x) -alpha*x;
g = @(t, x) sqrt(2*sigma)*ones(size(x));

fprintf('Q7.1: generating one EM trajectory with h = 2^{-10}\n');
tic
dW = sqrt(h)*randn(Nfine, 1);
X = euler_maruyama(f, g, X0, h, dW);
fprintf('Done in %.1f seconds\n\n', toc);

Delta_vec = 2.^(-(0:7));
alpha_est = zeros(size(Delta_vec));
Nobs_vec = zeros(size(Delta_vec));

for i = 1:length(Delta_vec)

    Delta = Delta_vec(i);

    % Since h = 2^{-10} and Delta = 2^{-i}, Delta/h is an integer
    ratio = round(Delta/h);

    % Synthetic observations X(n Delta)
    Xobs = X(1:ratio:end);

    Xn = Xobs(1:end-1);
    Xnp1 = Xobs(2:end);

    Sxx = sum(Xn.^2);
    Sxy = sum(Xn.*Xnp1);

    alpha_est(i) = -(1/Delta)*log(Sxy/Sxx);
    Nobs_vec(i) = length(Xn);

end

disp(table(Delta_vec(:), Nobs_vec(:), alpha_est(:), ...
    'VariableNames', {'Delta', 'Nobs', 'alpha_est'}));

%% Plot for Q7.1

figure;
plot(Delta_vec, alpha_est, 's-', 'LineWidth', 2);
hold on;
plot(Delta_vec, alpha*ones(size(Delta_vec)), '--', 'LineWidth', 2);

set(gca, 'XScale', 'log');
set(gca, 'XDir', 'reverse');
grid on;

xlabel('$\Delta$', 'Interpreter', 'latex');
ylabel('$\widetilde{\alpha}^{\Delta}_N$', 'Interpreter', 'latex');

legend('Estimator', 'Exact $\alpha$', ...
    'Location', 'best', ...
    'Interpreter', 'latex');

title('Q7.1 - Drift estimator for different sampling rates');

saveas(gcf, fullfile(plot_folder, 'Q7_1_alpha_estimator.png'));
savefig(gcf, fullfile(plot_folder, 'Q7_1_alpha_estimator.fig'));

%% ------------------------------------------------------------
%  Q7 - 2
%  CLT verification with Delta = 1 and M independent trajectories
% ------------------------------------------------------------

Delta = 1;
Nobs = round(T/Delta);
M = 1e4;

fprintf('\nQ7.2: generating %d independent trajectories at Delta = 1\n', M);

% Exact transition of the OU process at sampling distance Delta.
% This is much cheaper than generating every fine EM step, and gives
% directly the observations X(n Delta).

phi = exp(-alpha*Delta);
var_transition = (sigma/alpha)*(1 - exp(-2*alpha*Delta));

Sxx = zeros(M, 1);
Sxy = zeros(M, 1);

Xcurrent = X0*ones(M, 1);

tic
for n = 1:Nobs

    Xold = Xcurrent;

    Xcurrent = phi*Xold + sqrt(var_transition)*randn(M, 1);

    Sxx = Sxx + Xold.^2;
    Sxy = Sxy + Xold.*Xcurrent;

end
fprintf('Done in %.1f seconds\n\n', toc);

ratio = Sxy./Sxx;

% The estimator is defined when the empirical ratio is positive.
valid = ratio > 0;

alpha_est_CLT = NaN(M, 1);
alpha_est_CLT(valid) = -(1/Delta)*log(ratio(valid));

fprintf('Valid estimators: %d out of %d\n', sum(valid), M);

Z = sqrt(Nobs)*(alpha_est_CLT(valid) - alpha);

Sigma = (exp(2*alpha*Delta) - 1)/(Delta^2);

fprintf('Theoretical mean of Z: %.4f\n', 0);
fprintf('Sample mean of Z     : %.4f\n', mean(Z));
fprintf('Theoretical var of Z : %.4f\n', Sigma);
fprintf('Sample var of Z      : %.4f\n', var(Z));

%% Plot for Q7.2

z_plot = linspace(min(Z), max(Z), 1000);
normal_density = (1/sqrt(2*pi*Sigma))*exp(-z_plot.^2/(2*Sigma));

figure;
histogram(Z, 60, 'Normalization', 'pdf');
hold on;
plot(z_plot, normal_density, 'LineWidth', 2);

grid on;

xlabel('$z$', 'Interpreter', 'latex');
ylabel('density');

legend('Histogram of $\sqrt{N}(\widetilde{\alpha}_N^\Delta - \alpha)$', ...
    '$\mathcal{N}(0,\Sigma)$', ...
    'Location', 'best', ...
    'Interpreter', 'latex');

title('Q7.2 - Central limit theorem verification');

saveas(gcf, fullfile(plot_folder, 'Q7_2_CLT_histogram.png'));
savefig(gcf, fullfile(plot_folder, 'Q7_2_CLT_histogram.fig'));