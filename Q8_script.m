clear; clc; close all;

rng(0);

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
Delta = 1;

% Fine EM step for generating the synthetic observations
h = 2^(-10);

Nfine = round(T/h);
Nobs = round(T/Delta);

%% ------------------------------------------------------------
%  Q8 - Generate one long EM trajectory
% ------------------------------------------------------------

f = @(t, x) -alpha*x;
g = @(t, x) sqrt(2*sigma)*ones(size(x));

fprintf('Q8: generating one EM trajectory with h = 2^{-10}\n');

tic
dW = sqrt(h)*randn(Nfine, 1);
X = euler_maruyama(f, g, X0, h, dW);
fprintf('Done in %.1f seconds\n\n', toc);

%% Synthetic observations at sampling rate Delta = 1

ratio = round(Delta/h);

if abs(ratio*h - Delta) > 1e-12
    error('Delta/h must be an integer.');
end

Xobs = X(1:ratio:end);

% Keep exactly Nobs+1 observations
Xobs = Xobs(1:Nobs+1);

Xn_all = Xobs(1:end-1);
Xnp1_all = Xobs(2:end);

%% ------------------------------------------------------------
%  Q8 - Precompute cumulative sums
% ------------------------------------------------------------

% The nonlinear system is evaluated many times, for n = 2,...,N.
% To avoid recomputing sums from scratch, we store cumulative sums.

C.x      = cumsum(Xn_all);
C.x2     = cumsum(Xn_all.^2);
C.x3     = cumsum(Xn_all.^3);
C.x4     = cumsum(Xn_all.^4);

C.xy     = cumsum(Xn_all.*Xnp1_all);
C.x2y    = cumsum((Xn_all.^2).*Xnp1_all);

C.xy2    = cumsum(Xn_all.*(Xnp1_all.^2));
C.x2y2   = cumsum((Xn_all.^2).*(Xnp1_all.^2));

%% ------------------------------------------------------------
%  Q8 - Solve nonlinear system for n = 2,...,N
% ------------------------------------------------------------

n_vec = 2:Nobs;

alpha_est = NaN(size(n_vec));
sigma_est = NaN(size(n_vec));

% We solve the system in log-variables:
% z = [log(a); log(s)].
% This keeps a > 0 and s > 0 automatically.
% The initial guess in the original variables is [1/2; 1/2].
z_guess = log([0.5; 0.5]);

options = optimoptions('fsolve', ...
    'Display', 'off', ...
    'FunctionTolerance', 1e-10, ...
    'StepTolerance', 1e-10, ...
    'MaxIterations', 100, ...
    'MaxFunctionEvaluations', 1000);

fprintf('Solving nonlinear systems for n = 2,...,%d\n', Nobs);

tic
n_fail = 0;

for k = 1:length(n_vec)

    n = n_vec(k);

    F = @(z) Q8_system_log(z, C, n, Delta);

    [z_sol, ~, exitflag] = fsolve(F, z_guess, options);

    % If the solver fails, retry from the original suggested initial guess.
    if exitflag <= 0
        [z_sol_retry, ~, exitflag_retry] = fsolve(F, log([0.5; 0.5]), options);

        if exitflag_retry > 0
            z_sol = z_sol_retry;
            exitflag = exitflag_retry;
        end
    end

    if exitflag > 0

        theta_sol = exp(z_sol);

        alpha_est(k) = theta_sol(1);
        sigma_est(k) = theta_sol(2);

        % Use current solution as initial guess for the next n.
        z_guess = z_sol;

    else

        n_fail = n_fail + 1;

        % If possible, keep the previous value to avoid holes in the plot.
        if k > 1
            alpha_est(k) = alpha_est(k-1);
            sigma_est(k) = sigma_est(k-1);
            z_guess = log([alpha_est(k); sigma_est(k)]);
        end

    end

end

fprintf('Done in %.1f seconds\n', toc);
fprintf('Number of failed fsolve calls: %d\n\n', n_fail);

fprintf('Final estimate with n = %d:\n', Nobs);
fprintf('alpha estimate : %.6f\n', alpha_est(end));
fprintf('sigma estimate : %.6f\n\n', sigma_est(end));

%% ------------------------------------------------------------
%  Q8 - Plot evolution of estimators
% ------------------------------------------------------------

fig1 = figure;

tiledlayout(2, 1);

nexttile;
plot(n_vec, alpha_est, 'LineWidth', 2);
hold on;
plot(n_vec, alpha*ones(size(n_vec)), '--', 'LineWidth', 2);
grid on;

xlabel('$n$', 'Interpreter', 'latex');
ylabel('$\widetilde{\alpha}^{\Delta}_n$', 'Interpreter', 'latex');

legend('Estimator', 'Exact $\alpha$', ...
    'Location', 'best', ...
    'Interpreter', 'latex');

title('Q8 - Evolution of drift estimator');

nexttile;
plot(n_vec, sigma_est, 'LineWidth', 2);
hold on;
plot(n_vec, sigma*ones(size(n_vec)), '--', 'LineWidth', 2);
grid on;

xlabel('$n$', 'Interpreter', 'latex');
ylabel('$\widetilde{\sigma}^{\Delta}_n$', 'Interpreter', 'latex');

legend('Estimator', 'Exact $\sigma$', ...
    'Location', 'best', ...
    'Interpreter', 'latex');

title('Q8 - Evolution of diffusion estimator');

save_plot_safe(fig1, plot_folder, 'Q8_estimators_evolution');

%% ------------------------------------------------------------
%  Local functions
% ------------------------------------------------------------

function F = Q8_system_log(z, C, n, Delta)

    % Positive parameters
    a = exp(z(1));
    s = exp(z(2));

    ea = exp(-a*Delta);
    e2a = exp(-2*a*Delta);

    % We use the first n increments, i.e. k = 0,...,n-1.
    %
    % B_k(a,s) =
    %   X_{k+1} - e^{-a Delta} X_k
    %   + X_{k+1}^2 - e^{-2a Delta} X_k^2
    %   - (s/a)(1 - e^{-2a Delta})
    %
    % The two equations are:
    %   sum X_k^2 B_k(a,s) = 0
    %   sum X_k   B_k(a,s) = 0

    G1 = ...
        C.x2y(n) ...
        - ea*C.x3(n) ...
        + C.x2y2(n) ...
        - e2a*C.x4(n) ...
        - (s/a)*(1 - e2a)*C.x2(n);

    G2 = ...
        C.xy(n) ...
        - ea*C.x2(n) ...
        + C.xy2(n) ...
        - e2a*C.x3(n) ...
        - (s/a)*(1 - e2a)*C.x(n);

    % Division by n does not change the zeros, but improves scaling.
    F = [G1; G2]/n;

end

function save_plot_safe(fig_handle, plot_folder, file_name)

    png_file = fullfile(plot_folder, [file_name, '.png']);
    fig_file = fullfile(plot_folder, [file_name, '.fig']);

    % Delete old files first. This avoids possible issues when overwriting.
    if exist(png_file, 'file')
        delete(png_file);
    end

    if exist(fig_file, 'file')
        delete(fig_file);
    end

    % Force MATLAB to finish drawing before saving.
    drawnow;

    % More stable than saveas(..., '.png'), which can trigger print timeout.
    exportgraphics(fig_handle, png_file, 'Resolution', 300);

    % Save editable MATLAB figure.
    savefig(fig_handle, fig_files);

end