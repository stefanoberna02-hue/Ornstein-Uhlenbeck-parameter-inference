%% Q8 - Joint spectral estimation of drift and diffusion parameters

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

%% Model and sampling parameters
alpha = 1;
sigma = 1;
X0 = 0;

T = 1e3;
Delta = 1;
h = 2^(-10);

Nfine = round(T/h);
Nobs = round(T/Delta);

f = @(t, x) -alpha*x;
g = @(t, x) sqrt(2*sigma)*ones(size(x));

%% Generate synthetic observations
dW = sqrt(h)*randn(Nfine, 1);
X = euler_maruyama(f, g, X0, h, dW);

stride = round(Delta/h);
if abs(stride*h - Delta) > 1e-12
    error('q8:InvalidSamplingRate', ...
        'Delta must be an integer multiple of h.');
end

X_obs = X(1:stride:end);
X_obs = X_obs(1:Nobs + 1);

X_n = X_obs(1:end-1);
X_np1 = X_obs(2:end);

%% Cumulative moments used by the nonlinear system
C.x = cumsum(X_n);
C.x2 = cumsum(X_n.^2);
C.x3 = cumsum(X_n.^3);
C.x4 = cumsum(X_n.^4);

C.xy = cumsum(X_n.*X_np1);
C.x2y = cumsum((X_n.^2).*X_np1);
C.xy2 = cumsum(X_n.*(X_np1.^2));
C.x2y2 = cumsum((X_n.^2).*(X_np1.^2));

%% Solve the nonlinear system for n = 2,...,N
n_values = 2:Nobs;
alpha_estimate = NaN(size(n_values));
sigma_estimate = NaN(size(n_values));

% Solve in logarithmic variables to enforce a > 0 and s > 0.
z_guess = log([0.5; 0.5]);

options = optimoptions('fsolve', ...
    'Display', 'off', ...
    'FunctionTolerance', 1e-10, ...
    'StepTolerance', 1e-10, ...
    'MaxIterations', 100, ...
    'MaxFunctionEvaluations', 1000);

num_failures = 0;

for i = 1:numel(n_values)
    n = n_values(i);
    system_function = @(z) estimating_system_log(z, C, n, Delta);

    [z_solution, ~, exitflag] = fsolve(system_function, z_guess, options);

    if exitflag <= 0
        [z_retry, ~, retry_exitflag] = fsolve( ...
            system_function, log([0.5; 0.5]), options);

        if retry_exitflag > 0
            z_solution = z_retry;
            exitflag = retry_exitflag;
        end
    end

    if exitflag > 0
        theta = exp(z_solution);
        alpha_estimate(i) = theta(1);
        sigma_estimate(i) = theta(2);
        z_guess = z_solution;
    else
        num_failures = num_failures + 1;

        if i > 1 && isfinite(alpha_estimate(i - 1)) ...
                && isfinite(sigma_estimate(i - 1))
            alpha_estimate(i) = alpha_estimate(i - 1);
            sigma_estimate(i) = sigma_estimate(i - 1);
            z_guess = log([alpha_estimate(i); sigma_estimate(i)]);
        end
    end
end

results = table( ...
    n_values(:), alpha_estimate(:), sigma_estimate(:), ...
    'VariableNames', {'NumObservations', 'AlphaEstimate', 'SigmaEstimate'});

writetable(results, ...
    fullfile(result_dir, 'q8_joint_parameter_estimation.csv'));

fprintf('Failed fsolve calls: %d\n', num_failures);
fprintf('Final alpha estimate: %.6f\n', alpha_estimate(end));
fprintf('Final sigma estimate: %.6f\n', sigma_estimate(end));

%% Plot estimator evolution
fig = figure('Name', 'Q8 - Joint parameter estimation');
tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
plot(n_values, alpha_estimate, 'LineWidth', 2);
hold on;
yline(alpha, '--', 'LineWidth', 2);
grid on;
xlabel('$n$', 'Interpreter', 'latex');
ylabel('$\widetilde{\alpha}^{\Delta}_n$', 'Interpreter', 'latex');
legend('Estimator', 'Exact $\alpha$', ...
    'Interpreter', 'latex', 'Location', 'best');
title('Q8 - Evolution of drift estimator');

nexttile;
plot(n_values, sigma_estimate, 'LineWidth', 2);
hold on;
yline(sigma, '--', 'LineWidth', 2);
grid on;
xlabel('$n$', 'Interpreter', 'latex');
ylabel('$\widetilde{\sigma}^{\Delta}_n$', 'Interpreter', 'latex');
legend('Estimator', 'Exact $\sigma$', ...
    'Interpreter', 'latex', 'Location', 'best');
title('Q8 - Evolution of diffusion estimator');

save_figure(fig, fullfile(figure_dir, 'q8_estimators_evolution.png'));

%% Local function
function F = estimating_system_log(z, C, n, Delta)
%ESTIMATING_SYSTEM_LOG Evaluate the Q8 system in log-parameters.

% Positive candidate parameters.
a = exp(z(1));
s = exp(z(2));

e_a = exp(-a*Delta);
e_2a = exp(-2*a*Delta);

G1 = C.x2y(n) ...
    - e_a*C.x3(n) ...
    + C.x2y2(n) ...
    - e_2a*C.x4(n) ...
    - (s/a)*(1 - e_2a)*C.x2(n);

G2 = C.xy(n) ...
    - e_a*C.x2(n) ...
    + C.xy2(n) ...
    - e_2a*C.x3(n) ...
    - (s/a)*(1 - e_2a)*C.x(n);

% Scaling by n does not change the zeros and improves conditioning.
F = [G1; G2]/n;

end
